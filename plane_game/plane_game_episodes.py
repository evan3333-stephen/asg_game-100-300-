import pygame
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque
import math
import time

# ===================== 高速参数配置 =====================
SCREEN_WIDTH = 900
SCREEN_HEIGHT = 600
AIRCRAFT_SIZE = 30
AIRCRAFT_SPEED = 8       # 高速移速
ENEMY_SIZE = 25
ENEMY_SPEED = 5          # 高速敌机
ENEMY_NUM = 4
BULLET_SIZE = 5
BULLET_SPEED = 12        # 高速子弹
FPS_TRAIN = 60           # 训练帧率（保留渲染，适中帧率）
FPS_PLAY = 60
WHITE = (255,255,255); BLUE = (0,191,255); RED = (255,69,0); YELLOW = (255,215,0); PURPLE = (138,43,226); BLACK = (0,0,0)
LEARNING_RATE = 0.001; GAMMA = 0.95; BATCH_SIZE = 32
EPSILON_INIT = 0.9; EPSILON_MIN = 0.1; EPSILON_DECAY = 0.99  # 衰减加快，适配100轮
MEMORY_CAPACITY = 3000  # 经验池精简

# 初始化Pygame（保留完整渲染）
pygame.init()
pygame.display.set_caption('DQN Aircraft Battle - 100 Episodes (Full UI)')
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
clock = pygame.time.Clock()
font = pygame.font.SysFont('Arial', 36)
small_font = pygame.font.SysFont('Arial', 24)

# ===================== DQN Network（不变） =====================
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, action_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        return self.fc4(x)

# ===================== DQN Agent =====================
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=MEMORY_CAPACITY)
        self.gamma = GAMMA; self.epsilon = EPSILON_INIT; self.epsilon_min = EPSILON_MIN; self.epsilon_decay = EPSILON_DECAY
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.criterion = nn.MSELoss()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            act_values = self.model(state)
        return torch.argmax(act_values[0]).item()

    def replay(self):
        if len(self.memory) < BATCH_SIZE:
            return
        batch = random.sample(self.memory, BATCH_SIZE)
        for state, action, reward, next_state, done in batch:
            state = torch.FloatTensor(state).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            target = reward if done else reward + self.gamma * torch.max(self.model(next_state)).item()
            target_f = self.model(state)
            target_f[action] = target
            self.optimizer.zero_grad()
            loss = self.criterion(target_f, self.model(state))
            loss.backward()
            self.optimizer.step()
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_model(self, name="dqn_aircraft_100ep.pth"):
        torch.save(self.model.state_dict(), name)
        print(f"[Model Saved] {name}")

    def load_model(self, name="dqn_aircraft_100ep.pth"):
        self.model.load_state_dict(torch.load(name, map_location=self.device))
        self.model.eval()
        self.epsilon = 0.0
        print(f"[Model Loaded] {name} | Device: {self.device}")

# ===================== Game Object Classes =====================
class Aircraft:
    def __init__(self, color, is_ai=False):
        self.x = SCREEN_WIDTH//2 - AIRCRAFT_SIZE//2
        self.y = SCREEN_HEIGHT - AIRCRAFT_SIZE - 20
        self.size = AIRCRAFT_SIZE
        self.speed = AIRCRAFT_SPEED
        self.color = color; self.is_ai = is_ai; self.bullets = []

    def move(self, action):
        if action == 0 and self.y - self.speed > 0: self.y -= self.speed
        elif action == 1 and self.y + self.speed + self.size < SCREEN_HEIGHT: self.y += self.speed
        elif action == 2 and self.x - self.speed > 0: self.x -= self.speed
        elif action == 3 and self.x + self.speed + self.size < SCREEN_WIDTH: self.x += self.speed
        elif action == 4: self.shoot()

    def shoot(self):
        if len(self.bullets) < 4:
            bullet_x = self.x + self.size//2 - BULLET_SIZE//2
            bullet_y = self.y - BULLET_SIZE
            self.bullets.append(Bullet(bullet_x, bullet_y, PURPLE if self.is_ai else YELLOW, self.is_ai))

    def draw(self):
        # 完整绘制战机和子弹（训练/对战均生效）
        center_x = self.x + self.size//2; center_y = self.y + self.size//2
        pygame.draw.polygon(screen, self.color, [(center_x, self.y), (self.x+self.size, center_y), (center_x, self.y+self.size), (self.x, center_y)])
        for bullet in self.bullets:
            bullet.draw(); bullet.move()
        self.bullets = [b for b in self.bullets if not b.out_of_bounds()]

    def get_position(self):
        return (self.x, self.y)

class Enemy:
    def __init__(self):
        self.x = random.randint(0, SCREEN_WIDTH - ENEMY_SIZE)
        self.y = random.randint(-100, -ENEMY_SIZE)
        self.size = ENEMY_SIZE; self.speed = ENEMY_SPEED

    def move(self):
        self.y += self.speed
        if self.y > SCREEN_HEIGHT: self.reset()

    def reset(self):
        self.x = random.randint(0, SCREEN_WIDTH - ENEMY_SIZE)
        self.y = random.randint(-100, -ENEMY_SIZE)

    def draw(self):
        pygame.draw.circle(screen, RED, (int(self.x+self.size/2), int(self.y+self.size/2)), self.size//2)

    def get_position(self):
        return (self.x, self.y)

class Bullet:
    def __init__(self, x, y, color, is_ai_bullet):
        self.x = x; self.y = y; self.size = BULLET_SIZE
        self.speed = BULLET_SPEED
        self.color = color; self.is_ai_bullet = is_ai_bullet

    def move(self):
        self.y += self.speed if self.is_ai_bullet else -self.speed

    def draw(self):
        pygame.draw.rect(screen, self.color, (self.x, self.y, self.size, self.size))

    def out_of_bounds(self):
        return self.y < 0 or self.y > SCREEN_HEIGHT

# ===================== Game Core Class =====================
class AircraftBattleGame:
    def __init__(self):
        self.state_size = 36; self.action_size = 6
        self.agent = DQNAgent(self.state_size, self.action_size)
        self.enemy_num = ENEMY_NUM; self.reset()

    def reset(self):
        self.ai_aircraft = Aircraft(BLUE, is_ai=True)
        self.enemies = [Enemy() for _ in range(self.enemy_num)]
        self.score = 0; self.done = False
        return self.get_state()

    def get_state(self):
        ai_x, ai_y = self.ai_aircraft.get_position()
        state = [ai_x/SCREEN_WIDTH, ai_y/SCREEN_HEIGHT, (SCREEN_WIDTH-ai_x)/SCREEN_WIDTH, (SCREEN_HEIGHT-ai_y)/SCREEN_HEIGHT]
        for enemy in self.enemies:
            en_x, en_y = enemy.get_position()
            dist = math.hypot(ai_x-en_x, ai_y-en_y)/math.hypot(SCREEN_WIDTH, SCREEN_HEIGHT)
            state.extend([en_x/SCREEN_WIDTH, en_y/SCREEN_HEIGHT, dist])
        for bullet in self.ai_aircraft.bullets:
            state.extend([bullet.x/SCREEN_WIDTH, bullet.y/SCREEN_HEIGHT])
        while len(state) < self.state_size:
            state.append(0.0)
        return np.array(state[:self.state_size], dtype=np.float32)

    def get_reward(self):
        reward = 1
        ai_rect = pygame.Rect(self.ai_aircraft.x, self.ai_aircraft.y, self.ai_aircraft.size, self.ai_aircraft.size)
        for enemy in self.enemies:
            en_rect = pygame.Rect(enemy.x, enemy.y, enemy.size, enemy.size)
            if ai_rect.colliderect(en_rect):
                reward -= 200
                self.done = True
            dist = math.hypot(self.ai_aircraft.x-enemy.x, self.ai_aircraft.y-enemy.y)
            reward += (SCREEN_WIDTH - dist)/SCREEN_WIDTH * 0.5
        for bullet in self.ai_aircraft.bullets:
            bl_rect = pygame.Rect(bullet.x, bullet.y, bullet.size, bullet.size)
            for enemy in self.enemies:
                en_rect = pygame.Rect(enemy.x, enemy.y, enemy.size, enemy.size)
                if bl_rect.colliderect(en_rect):
                    reward += 80
                    enemy.reset()
                    self.score += 10
        if self.ai_aircraft.x<30 or self.ai_aircraft.x>SCREEN_WIDTH-60 or self.ai_aircraft.y<30 or self.ai_aircraft.y>SCREEN_HEIGHT-60:
            reward -= 15
        return reward

    def step(self, action):
        self.ai_aircraft.move(action)
        for enemy in self.enemies: enemy.move()
        self.score += 1
        reward = self.get_reward()
        next_state = self.get_state()
        return next_state, reward, self.done

    def draw_train(self):
        # 保留完整的训练阶段UI渲染
        screen.fill(WHITE)
        self.ai_aircraft.draw()
        for enemy in self.enemies: enemy.draw()
        # 实时显示训练信息
        score_text = font.render(f"Score: {self.score}", True, BLACK)
        eps_text = small_font.render(f"Epsilon: {round(self.agent.epsilon,3)}", True, BLACK)
        ep_text = small_font.render(f"Episode: {self.current_ep+1}/{self.total_ep}", True, BLACK)
        screen.blit(score_text, (10, 10))
        screen.blit(eps_text, (10, 50))
        screen.blit(ep_text, (10, 80))
        pygame.display.flip()

    def draw_play(self, player_score, ai_score):
        # 对战阶段渲染不变
        screen.fill(WHITE)
        self.player_aircraft.draw(); self.ai_aircraft.draw()
        for enemy in self.enemies: enemy.draw()
        screen.blit(font.render(f"Player: {player_score}", True, YELLOW), (10,10))
        screen.blit(font.render(f"AI: {ai_score}", True, PURPLE), (SCREEN_WIDTH-150,10))
        screen.blit(small_font.render(f"WSAD: Move | SPACE: Shoot | ESC: Quit", True, BLACK), (SCREEN_WIDTH//2-180,10))
        pygame.display.flip()

    def train(self, episodes=100):
        # 固定100轮训练，保留完整UI渲染
        self.total_ep = episodes; self.current_ep = 0
        print(f"[Start Training] 100 Episodes | Full UI Render | Device: {self.agent.device}")
        print(f"[Params] LR: {LEARNING_RATE} | Gamma: {GAMMA} | Batch: {BATCH_SIZE}")
        start_time = time.time()
        for ep in range(episodes):
            self.current_ep = ep
            state = self.reset(); total_reward = 0
            while not self.done:
                action = self.agent.act(state)
                next_state, reward, done = self.step(action)
                self.agent.remember(state, action, reward, next_state, done)
                self.agent.replay()
                state = next_state; total_reward += reward
                self.draw_train()  # 执行完整UI渲染
                clock.tick(FPS_TRAIN)
            # 每20轮打印日志，适配100轮节奏
            if (ep+1) % 20 == 0:
                print(f"[Episode {ep+1}/100] Reward: {round(total_reward,2)} | Epsilon: {round(self.agent.epsilon,3)} | Score: {self.score}")
            if (ep+1) % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.agent.save_model()
        train_time = time.time() - start_time
        print(f"[Training Finished] Total Time: {round(train_time/60,2)} mins | Final Epsilon: {round(self.agent.epsilon,3)}")

    def play_vs_ai(self):
        # 加载100轮训练的模型，进入对战
        self.agent.load_model()
        self.player_aircraft = Aircraft(YELLOW, is_ai=False)
        self.ai_aircraft = Aircraft(BLUE, is_ai=True)
        self.enemies = [Enemy() for _ in range(self.enemy_num)]
        player_score = 0; ai_score = 0
        print("[Start Battle] Player (Yellow) vs AI (Blue) | WSAD: Move | SPACE: Shoot | ESC: Quit")
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
            # 玩家操作
            keys = pygame.key.get_pressed()
            if keys[pygame.K_w]: self.player_aircraft.y = max(0, self.player_aircraft.y - self.player_aircraft.speed)
            if keys[pygame.K_s]: self.player_aircraft.y = min(SCREEN_HEIGHT - self.player_aircraft.size, self.player_aircraft.y + self.player_aircraft.speed)
            if keys[pygame.K_a]: self.player_aircraft.x = max(0, self.player_aircraft.x - self.player_aircraft.speed)
            if keys[pygame.K_d]: self.player_aircraft.x = min(SCREEN_WIDTH - self.player_aircraft.size, self.player_aircraft.x + self.player_aircraft.speed)
            if keys[pygame.K_SPACE]: self.player_aircraft.shoot()
            # AI决策
            ai_state = self.get_state()
            ai_action = self.agent.act(ai_state)
            self.ai_aircraft.move(ai_action)
            # 碰撞检测
            for enemy in self.enemies:
                enemy.move()
                for p_bullet in self.player_aircraft.bullets:
                    if pygame.Rect(p_bullet.x, p_bullet.y, p_bullet.size, p_bullet.size).colliderect(pygame.Rect(enemy.x, enemy.y, enemy.size, enemy.size)):
                        player_score += 10; enemy.reset(); self.player_aircraft.bullets.remove(p_bullet)
                for a_bullet in self.ai_aircraft.bullets:
                    if pygame.Rect(a_bullet.x, a_bullet.y, a_bullet.size, a_bullet.size).colliderect(pygame.Rect(enemy.x, enemy.y, enemy.size, enemy.size)):
                        ai_score += 10; enemy.reset(); self.ai_aircraft.bullets.remove(a_bullet)
            self.draw_play(player_score, ai_score)
            clock.tick(FPS_PLAY)

# ===================== Main Entry =====================
if __name__ == "__main__":
    game = AircraftBattleGame()
    game.agent.load_model(name="dqn_aircraft_100ep.pth")
    # 直接启动对战模式
    game.play_vs_ai()
    pygame.quit()
