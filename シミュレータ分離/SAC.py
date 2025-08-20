# -----------------------------------------------------------------------------

import settings
settings.origin = (131.0, 33.0) # 国土地理院のやつー 原点を設定 https://www.gsi.go.jp/sokuchikijun/jpc.html
settings.lon_range = (130.441477997, 130.459649603)
settings.lat_range = (33.5743608505, 33.6011941495)
import osmnx as ox
import osmnx.distance
import environment as ev
import utils

n_of_airplanes = 2 # 機体の数
num_state = (8 + 5) * n_of_airplanes # 機体xy座標, 速度, 角度(sin, cos), 目標xy座標, 経過時間とモードが6種類(1次元減らして5)
num_action = 2 * n_of_airplanes

lat, lon = 33.58751187483, 130.44847715095
G = ox.graph_from_point((lat, lon), dist=4500, network_type='none', simplify=False, custom_filter='["aeroway"~"taxiway|runway|parking_position"]')
osmnx.distance.set_geoms(G)

fuk = ev.Airport(G)
fuk.set_spots("./spots_json/spots_fukuoka.json")
fuk.set_runways("./runways_json/runways_fukuoka.json")
env = ev.Env(fuk, n_of_airplanes)



from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#from tqdm import tqdm
#import seaborn as sns
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_dir_path = Path('SACmodel')
if not model_dir_path.exists():
    model_dir_path.mkdir(parents=True)
    
result_dir_path = Path('result')
if not result_dir_path.exists():
    result_dir_path.mkdir(parents=True)

args = {
    'gamma': 0.999,
    'tau': 0.005,
    'alpha': 0.3,
    'batch_size': 256,
    'hidden_size': 256,
    'max_steps': 240,
    'start_episodes': 200,
    'update_after': 150, # 開始何エピソード後からパラメータの更新を行うか
    'updates_per_step': 1,
    'target_update_interval': 1,
    'memory_size': 1000000,
    'epochs': 1500,
    'eval_interval': 10
}

agent = SoftActorCriticModel(
    state_dim=num_state, action_dim=num_action,
    action_scale=1.0, args=args, device=device
)
memory = ReplayMemory(args['memory_size'])

episode_reward_list = []
eval_reward_list = []

n_steps = 0
n_update = 0
for i_episode in range(1, args['epochs'] + 1):

    episode_reward = 0
    steps_in_episode = 0
    done = False
    state = env.reset()

    while not done:
        if steps_in_episode % 10 == 0:
            print(f"episode: {i_episode}, step: {steps_in_episode}")
        
        if args['start_episodes'] > i_episode:
            action = []
            action_env = []
            for i in range(n_of_airplanes):
                cd = utils.latlonCoord([random.uniform(settings.lon_range[0], settings.lon_range[1]), random.uniform(settings.lat_range[0], settings.lat_range[1])]).xy
                action_env.append(cd)
                agent_coord = utils.RL_Coord.to_rl_coord(cd)
                action += agent_coord
        else:
            action = agent.select_action(state)
            action = [float(i) for i in action]

            action_env = []
            for i in range(n_of_airplanes):
                action_env.append( utils.RL_Coord.from_rl_coord( (action[2*i], action[2*i+1]) ) )

        if len(memory) > args['batch_size'] and i_episode >= args["update_after"]:
            agent.update_parameters(memory, args['batch_size'], n_update)
            n_update += 1

        env.interpret_actions(action_env)
        if steps_in_episode == args['max_steps'] - 1:
            next_state, reward, done = env.step(end_ep=True)
        else:
            next_state, reward, done = env.step()
        steps_in_episode += 1
        n_steps += 1
        episode_reward += reward

        memory.push(state=state, action=action, reward=reward, next_state=next_state, mask=float(not done))
        if reward > 5: args["update_after"] = 0 # 離陸したらその直後からすぐ学習を始める

        state = next_state

    episode_reward_list.append(episode_reward)
    print(f"episode: {i_episode} total reward: {episode_reward}, avg reward per step: {episode_reward/(steps_in_episode+1)}")

"""     if i_episode % args['eval_interval'] == 0:
        avg_reward = 0.
        for _  in range(args['eval_interval']):
            state = env.reset()
            episode_reward = 0
            done = False
            while not done:
                with torch.no_grad():
                    action = agent.select_action(state, evaluate=True)
                next_state, reward, done, _ = env.step(action)
                episode_reward += reward
                state = next_state
            avg_reward += episode_reward
        avg_reward /= args['eval_interval']
        eval_reward_list.append(avg_reward)

        print("Episode: {}, Eval Avg. Reward: {:.0f}".format(i_episode, avg_reward)) """


torch.save(agent.actor_net.to('cpu').state_dict(), model_dir_path.joinpath('sac_actor_09999gamma.pth'))