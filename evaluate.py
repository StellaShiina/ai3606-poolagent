"""
evaluate.py - Agent 评估脚本

功能：
- 让两个 Agent 进行多局对战
- 统计胜负和得分
- 支持切换先后手和球型分配

使用方式：
1. 修改 agent_b 为你设计的待测试的 Agent， 与课程提供的BasicAgent对打
2. 调整 n_games 设置对战局数（评分时设置为120局来计算胜率）
3. 运行脚本查看结果
"""

# 导入必要的模块
from utils import set_random_seed
from poolenv import PoolEnv
from agents import BasicAgent, BasicAgentPro, NewAgent, NewAgentPro
import time
from datetime import datetime

# 设置随机种子，enable=True 时使用固定种子，enable=False 时使用完全随机
# 根据需求，我们在这里统一设置随机种子，确保 agent 双方的全局击球扰动使用相同的随机状态
# provbasic
# actual_seed = set_random_seed(enable=True, seed=1997125078)
# actual_seed = set_random_seed(enable=True, seed=1249889278)
# provpro
actual_seed = set_random_seed(enable=True, seed=342422587)


env = PoolEnv()
results = {'AGENT_A_WIN': 0, 'AGENT_B_WIN': 0, 'SAME': 0}
n_games = 120  # 对战局数 自己测试时可以修改 扩充为120局为了减少随机带来的扰动

## 选择对打的对手
# agent_a, agent_b = BasicAgent(), NewAgent() # 与 BasicAgent 对打
# agent_a, agent_b = BasicAgentPro(), NewAgent() # 与 BasicAgentPro 对打
# agent_a, agent_b = BasicAgent(), NewAgentPro()
agent_a, agent_b = BasicAgentPro(), NewAgentPro()

players = [agent_a, agent_b]  # 用于切换先后手
target_ball_choice = ['solid', 'solid', 'stripe', 'stripe']  # 轮换球型
game_times = []  # 记录每局比赛用时

for i in range(n_games): 
    print()
    print(f"------- 第 {i} 局比赛开始 -------")
    start_time = time.time()  # 记录本局开始时间
    env.reset(target_ball=target_ball_choice[i % 4])
    player_class = players[i % 2].__class__.__name__
    ball_type = target_ball_choice[i % 4]
    print(f"本局 Player A: {player_class}, 目标球型: {ball_type}")
    while True:
        player = env.get_curr_player()
        print(f"[第{env.hit_count}次击球] player: {player}")
        obs = env.get_observation(player)
        if player == 'A':
            action = players[i % 2].decision(*obs)
        else:
            action = players[(i + 1) % 2].decision(*obs)
        step_info = env.take_shot(action)
        
        # 统计功能：完全被动，不影响比赛结果
        # 使用 try-except 确保统计错误不会影响游戏流程
        try:
            current_agent = players[i % 2] if player == 'A' else players[(i + 1) % 2]
            
            # 检查当前 Agent 是否支持统计功能（BasicAgent 或 NewAgent）
            if hasattr(current_agent, 'record_loss_from_step_info'):
                # 快速检查关键字段，避免多次字典查找
                white_in = step_info.get('WHITE_BALL_INTO_POCKET', False)
                black_in = step_info.get('BLACK_BALL_INTO_POCKET', False)
                
                # 只在有需要记录的情况时才处理（短路评估）
                has_foul = (step_info.get('FOUL_FIRST_HIT', False) or 
                           step_info.get('NO_POCKET_NO_RAIL', False) or 
                           step_info.get('NO_HIT', False))
                
                if white_in or black_in or has_foul:
                    # 判断是否为误打黑8（只在黑8进袋且不是同时进袋时判断）
                    is_illegal_eight = False
                    if black_in and not white_in:  # 只有黑8进袋，白球未进袋
                        balls_before = step_info.get('BALLS')
                        if balls_before:
                            # 快速检查：只检查前几个目标球，避免遍历所有球
                            targets = env.player_targets.get(player, [])
                            for bid in targets[:3]:  # 只检查前3个，通常足够判断
                                if bid in balls_before and balls_before[bid].state.s != 4:
                                    is_illegal_eight = True
                                    break
                    
                    # 统计方法只更新内部字典，不返回任何值，不影响游戏状态
                    current_agent.record_loss_from_step_info(step_info, is_instant_loss=is_illegal_eight)
        except Exception:
            # 统计功能出错时静默处理，不影响比赛
            pass
        
        done, info = env.get_done()
        if not done:
            # poolenv中已有打印，无需再输出
            # if step_info.get('FOUL_FIRST_HIT'):
            #     print("本杆判罚：首次接触对方球或黑8，直接交换球权。")
            # if step_info.get('NO_POCKET_NO_RAIL'):
            #     print("本杆判罚：无进球且母球或目标球未碰库，直接交换球权。")
            # if step_info.get('NO_HIT'):
            #     print("本杆判罚：白球未接触任何球，直接交换球权。")
            # if step_info.get('ME_INTO_POCKET'):
            #     print(f"我方球入袋：{step_info['ME_INTO_POCKET']}")
            if step_info.get('ENEMY_INTO_POCKET'):
                print(f"对方球入袋：{step_info['ENEMY_INTO_POCKET']}")
        if done:
            # 记录本局用时
            elapsed_time = time.time() - start_time
            game_times.append(elapsed_time)
            print(f"第 {i} 局比赛结束，用时: {elapsed_time:.2f} 秒")
            
            # 统计结果（player A/B 转换为 agent A/B） 
            if info['winner'] == 'SAME':
                results['SAME'] += 1
            elif info['winner'] == 'A':
                results[['AGENT_A_WIN', 'AGENT_B_WIN'][i % 2]] += 1
            else:
                results[['AGENT_A_WIN', 'AGENT_B_WIN'][(i+1) % 2]] += 1
            break

# 计算分数：胜1分，负0分，平局0.5
results['AGENT_A_SCORE'] = results['AGENT_A_WIN'] * 1 + results['SAME'] * 0.5
results['AGENT_B_SCORE'] = results['AGENT_B_WIN'] * 1 + results['SAME'] * 0.5

# 计算时间统计
total_time = sum(game_times)
avg_time = total_time / len(game_times) if game_times else 0
results['TOTAL_TIME'] = f"{total_time:.2f} 秒"
results['AVG_TIME'] = f"{avg_time:.2f} 秒"
results['MIN_TIME'] = f"{min(game_times):.2f} 秒" if game_times else "0.00 秒"
results['MAX_TIME'] = f"{max(game_times):.2f} 秒" if game_times else "0.00 秒"

print("\n最终结果：", results)

# 打印两个 Agent 的判负原因统计（如果支持）
if hasattr(agent_a, 'print_loss_statistics'):
    agent_a.print_loss_statistics()
if hasattr(agent_b, 'print_loss_statistics'):
    agent_b.print_loss_statistics()

# 打印随机种子，保证结果可复现
print("\n" + "="*60)
print(f"本次运行使用的随机种子: {actual_seed}")
print("="*60)
print("提示：要复现本次结果，请在 evaluate.py 中设置：")
print(f"    set_random_seed(enable=True, seed={actual_seed})")
print("="*60 + "\n")

# 日志记录功能
def write_training_log(results, agent_a, agent_b, n_games, actual_seed, game_times):
    """
    将训练结果写入日志文件（追加模式）
    
    参数：
        results: 训练结果字典
        agent_a: Agent A对象
        agent_b: Agent B对象
        n_games: 对战局数
        actual_seed: 使用的随机种子
        game_times: 每局比赛用时列表
    """
    log_file = "result_log.txt"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        with open(log_file, 'a', encoding='utf-8') as f:
            # 写入分隔线和时间戳
            f.write("\n" + "="*80 + "\n")
            f.write(f"训练时间: {timestamp}\n")
            f.write("="*80 + "\n\n")
            
            # 写入基本配置信息
            f.write("【训练配置】\n")
            f.write(f"  对战局数: {n_games}\n")
            f.write(f"  Agent A: {agent_a.__class__.__name__}\n")
            f.write(f"  Agent B: {agent_b.__class__.__name__}\n")
            f.write(f"  随机种子: {actual_seed}\n")
            f.write("\n")
            
            # 写入胜负统计
            f.write("【胜负统计】\n")
            f.write(f"  Agent A 获胜: {results['AGENT_A_WIN']} 局\n")
            f.write(f"  Agent B 获胜: {results['AGENT_B_WIN']} 局\n")
            f.write(f"  平局: {results['SAME']} 局\n")
            f.write("\n")
            
            # 写入得分统计
            f.write("【得分统计】\n")
            f.write(f"  Agent A 得分: {results['AGENT_A_SCORE']:.2f}\n")
            f.write(f"  Agent B 得分: {results['AGENT_B_SCORE']:.2f}\n")
            agent_a_win_rate = (results['AGENT_A_SCORE'] / n_games * 100) if n_games > 0 else 0
            agent_b_win_rate = (results['AGENT_B_SCORE'] / n_games * 100) if n_games > 0 else 0
            f.write(f"  Agent A 胜率: {agent_a_win_rate:.2f}%\n")
            f.write(f"  Agent B 胜率: {agent_b_win_rate:.2f}%\n")
            f.write("\n")
            
            # 写入时间统计
            f.write("【时间统计】\n")
            f.write(f"  总用时: {results['TOTAL_TIME']}\n")
            f.write(f"  平均每局: {results['AVG_TIME']}\n")
            f.write(f"  最短单局: {results['MIN_TIME']}\n")
            f.write(f"  最长单局: {results['MAX_TIME']}\n")
            f.write("\n")
            
            # 写入判负原因统计（如果Agent支持）
            if hasattr(agent_a, 'get_loss_statistics'):
                f.write("【Agent A 判负原因统计】\n")
                stats_a = agent_a.get_loss_statistics()
                for key, value in stats_a.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            if hasattr(agent_b, 'get_loss_statistics'):
                f.write("【Agent B 判负原因统计】\n")
                stats_b = agent_b.get_loss_statistics()
                for key, value in stats_b.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")
            
            # 写入复现提示
            f.write("【复现提示】\n")
            f.write(f"  要复现本次结果，请在 evaluate.py 中设置：\n")
            f.write(f"    set_random_seed(enable=True, seed={actual_seed})\n")
            f.write("\n")
            
            f.write("="*80 + "\n\n")
        
        print(f"训练结果已写入日志文件: {log_file}")
    except Exception as e:
        print(f"写入日志文件时发生错误: {e}")

# 写入训练日志
write_training_log(results, agent_a, agent_b, n_games, actual_seed, game_times)