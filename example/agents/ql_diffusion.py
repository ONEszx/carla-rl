# Copyright 2022 Twitter, Inc and Zhendong Wang.
# SPDX-License-Identifier: Apache-2.0



import copy
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from utils.logger import logger

from agents.diffusion import Diffusion
from agents.model import MLP
from agents.helpers import EMA


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        self.q1_model = nn.Sequential(nn.Linear(state_dim + action_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, 1))

        self.q2_model = nn.Sequential(nn.Linear(state_dim + action_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, 1))

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def q1(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x)

    def q_min(self, state, action):
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


class Diffusion_QL(object):
    def __init__(self,
                 state_dim,
                 action_dim,
                 max_action,
                 device,
                 discount,
                 tau,
                 max_q_backup=False,
                 eta=1.0,
                 beta_schedule='linear',
                 n_timesteps=100,
                 ema_decay=0.995,
                 step_start_ema=1000,
                 update_ema_every=5,
                 lr=3e-4,
                 lr_decay=False,
                 lr_maxt=1000,
                 grad_norm=1.0,
                 encoder=None,
                 encoder_lr=1e-4,
                 encoder_grad_norm=1.0,
                 finetune_encoder=False,
                 ):

        self.model = MLP(state_dim=state_dim, action_dim=action_dim, device=device)

        self.actor = Diffusion(state_dim=state_dim, action_dim=action_dim, model=self.model, max_action=max_action,
                               beta_schedule=beta_schedule, n_timesteps=n_timesteps,).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.lr_decay = lr_decay
        self.grad_norm = grad_norm
        self.encoder = encoder.to(device) if encoder is not None else None
        self.finetune_encoder = finetune_encoder and self.encoder is not None
        self.encoder_grad_norm = encoder_grad_norm
        self.encoder_optimizer = None
        if self.finetune_encoder:
            self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=encoder_lr)
        elif self.encoder is not None:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.step = 0
        self.step_start_ema = step_start_ema
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.actor)
        self.ema_model.eval()
        for param in self.ema_model.parameters():
            param.requires_grad = False
        self.update_ema_every = update_ema_every

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_target.eval()
        for param in self.critic_target.parameters():
            param.requires_grad = False
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

        if lr_decay:
            self.actor_lr_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=lr_maxt, eta_min=0.)
            self.critic_lr_scheduler = CosineAnnealingLR(self.critic_optimizer, T_max=lr_maxt, eta_min=0.)

        self.state_dim = state_dim
        self.max_action = max_action
        self.action_dim = action_dim
        self.discount = discount
        self.tau = tau
        self.eta = eta  # q_learning weight
        self.device = device
        self.max_q_backup = max_q_backup

    def step_ema(self):
        if self.step < self.step_start_ema:
            return
        self.ema.update_model_average(self.ema_model, self.actor)

    def _encode_state(self, state, detach=False):
        if self.encoder is None:
            return state
        if detach:
            with torch.no_grad():
                return self.encoder(state)
        return self.encoder(state)

    def train(self, replay_buffer, iterations, batch_size=100, log_writer=None,
              actor_replay_buffer=None, critic_replay_buffer=None):
        """Train Diffusion QL with optional actor/critic replay decoupling.

        Existing offline callers use ``replay_buffer`` for both updates. Online
        adaptation may emphasize informative transitions for the critic while
        keeping actor behavior cloning on a representative replay distribution.
        """
        actor_buffer = actor_replay_buffer or replay_buffer
        critic_buffer = critic_replay_buffer or replay_buffer
        metric = {'bc_loss': [], 'ql_loss': [], 'actor_loss': [], 'critic_loss': []}
        for _ in range(iterations):
            # -------------------------- Critic batch --------------------------
            state_c, action_c, next_state_c, reward_c, not_done_c = critic_buffer.sample(batch_size)
            if self.finetune_encoder:
                encoded_state_c = self._encode_state(state_c)
                encoded_next_state_c = self._encode_state(next_state_c, detach=True)
            else:
                encoded_state_c = self._encode_state(state_c, detach=self.encoder is not None)
                encoded_next_state_c = self._encode_state(next_state_c, detach=self.encoder is not None)

            current_q1, current_q2 = self.critic(encoded_state_c, action_c)
            actual_batch = encoded_next_state_c.shape[0]
            if self.max_q_backup:
                next_state_rpt = torch.repeat_interleave(encoded_next_state_c, repeats=10, dim=0)
                next_action_rpt = self.ema_model(next_state_rpt)
                target_q1, target_q2 = self.critic_target(next_state_rpt, next_action_rpt)
                target_q1 = target_q1.view(actual_batch, 10).max(dim=1, keepdim=True)[0]
                target_q2 = target_q2.view(actual_batch, 10).max(dim=1, keepdim=True)[0]
                target_q = torch.min(target_q1, target_q2)
            else:
                next_action = self.ema_model(encoded_next_state_c)
                target_q1, target_q2 = self.critic_target(encoded_next_state_c, next_action)
                target_q = torch.min(target_q1, target_q2)
            target_q = (reward_c + not_done_c * self.discount * target_q).detach()
            critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

            self.critic_optimizer.zero_grad()
            if self.encoder_optimizer is not None:
                self.encoder_optimizer.zero_grad()
            critic_loss.backward()
            if self.grad_norm > 0:
                critic_grad_norms = nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.grad_norm, norm_type=2)
            if self.encoder_optimizer is not None and self.encoder_grad_norm > 0:
                encoder_critic_grad_norm = nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=self.encoder_grad_norm, norm_type=2)
            self.critic_optimizer.step()
            if self.encoder_optimizer is not None:
                self.encoder_optimizer.step()

            # --------------------------- Actor batch --------------------------
            state_a, action_a, _, _, _ = actor_buffer.sample(batch_size)
            encoded_state_a = self._encode_state(state_a, detach=(self.encoder is not None and not self.finetune_encoder))
            bc_loss = self.actor.loss(action_a, encoded_state_a)
            new_action = self.actor(encoded_state_a)
            q1_new_action, q2_new_action = self.critic(encoded_state_a, new_action)
            if np.random.uniform() > 0.5:
                denominator = q2_new_action.abs().mean().detach().clamp_min(1e-6)
                q_loss = -q1_new_action.mean() / denominator
            else:
                denominator = q1_new_action.abs().mean().detach().clamp_min(1e-6)
                q_loss = -q2_new_action.mean() / denominator
            actor_loss = bc_loss + self.eta * q_loss

            self.actor_optimizer.zero_grad()
            if self.encoder_optimizer is not None:
                self.encoder_optimizer.zero_grad()
            actor_loss.backward()
            if self.grad_norm > 0:
                actor_grad_norms = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.grad_norm, norm_type=2)
            if self.encoder_optimizer is not None and self.encoder_grad_norm > 0:
                encoder_actor_grad_norm = nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=self.encoder_grad_norm, norm_type=2)
            self.actor_optimizer.step()
            if self.encoder_optimizer is not None:
                self.encoder_optimizer.step()

            if self.step % self.update_ema_every == 0:
                self.step_ema()
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            self.step += 1

            if log_writer is not None:
                if self.grad_norm > 0:
                    log_writer.add_scalar('Actor Grad Norm', actor_grad_norms.max().item(), self.step)
                    log_writer.add_scalar('Critic Grad Norm', critic_grad_norms.max().item(), self.step)
                if self.encoder_optimizer is not None and self.encoder_grad_norm > 0:
                    log_writer.add_scalar('Encoder Critic Grad Norm', encoder_critic_grad_norm.max().item(), self.step)
                    log_writer.add_scalar('Encoder Actor Grad Norm', encoder_actor_grad_norm.max().item(), self.step)
                log_writer.add_scalar('BC Loss', bc_loss.item(), self.step)
                log_writer.add_scalar('QL Loss', q_loss.item(), self.step)
                log_writer.add_scalar('Critic Loss', critic_loss.item(), self.step)
                log_writer.add_scalar('Target_Q Mean', target_q.mean().item(), self.step)
            metric['actor_loss'].append(actor_loss.item())
            metric['bc_loss'].append(bc_loss.item())
            metric['ql_loss'].append(q_loss.item())
            metric['critic_loss'].append(critic_loss.item())

        if self.lr_decay:
            self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()
        return metric

    def sample_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        state = self._encode_state(state, detach=self.encoder is not None)
        state_rpt = torch.repeat_interleave(state, repeats=50, dim=0)
        with torch.no_grad():
            action = self.actor.sample(state_rpt)
            q_value = self.critic_target.q_min(state_rpt, action).flatten()
            idx = torch.multinomial(F.softmax(q_value, dim=0), 1)
        return action[idx].cpu().data.numpy().flatten()

    def save_model(self, dir, id=None):
        os.makedirs(dir, exist_ok=True)
        if id is not None:
            torch.save(self.actor.state_dict(), f'{dir}/actor_{id}.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic_{id}.pth')
        else:
            torch.save(self.actor.state_dict(), f'{dir}/actor.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic.pth')

    def load_model(self, dir, id=None):
        if id is not None:
            actor_path = f'{dir}/actor_{id}.pth'
            critic_path = f'{dir}/critic_{id}.pth'
        else:
            actor_path = f'{dir}/actor.pth'
            critic_path = f'{dir}/critic.pth'

        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))
        # Target networks must start from the loaded checkpoint. Leaving them at
        # constructor initialization corrupts TD targets during resumed/online training.
        self.ema_model.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.ema_model.eval()
        self.critic_target.eval()


