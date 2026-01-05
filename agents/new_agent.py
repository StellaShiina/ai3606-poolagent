import math
import pooltool as pt
import numpy as np
from pooltool.objects import PocketTableSpecs, Table, TableType
from datetime import datetime
import copy
import random

from .agent import Agent

class NewAgent(Agent):
    """自定义 Agent 模板（待学生实现）"""
    
    def __init__(self):
        pass
    
    def decision(self, balls=None, my_targets=None, table=None):
        """决策方法
        
        参数：
            observation: (balls, my_targets, table)
        
        返回：
            dict: {'V0', 'phi', 'theta', 'a', 'b'}
        """
        return self._random_action()

def simulate_with_timeout(shot, timeout=3):
    """带超时保护的物理模拟
    
    参数：
        shot: pt.System 对象
        timeout: 超时时间（秒），默认3秒
    
    返回：
        bool: True 表示模拟成功，False 表示超时或失败
    
    说明：
        使用 signal.SIGALRM 实现超时机制（仅支持 Unix/Linux）
        超时后自动恢复，不会导致程序卡死
    """
    # 设置超时信号处理器
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)  # 设置超时时间
    
    try:
        pt.simulate(shot, inplace=True)
        signal.alarm(0)  # 取消超时
        return True
    except SimulationTimeoutError:
        print(f"[WARNING] 物理模拟超时（>{timeout}秒），跳过此次模拟")
        return False
    except Exception as e:
        signal.alarm(0)  # 取消超时
        raise e
    finally:
        signal.signal(signal.SIGALRM, old_handler)  # 恢复原处理器

# ============================================



def analyze_shot_for_reward(shot: pt.System, last_state: dict, player_targets: list):
    """
    分析击球结果并计算奖励分数（完全对齐台球规则）
    
    参数：
        shot: 已完成物理模拟的 System 对象
        last_state: 击球前的球状态，{ball_id: Ball}
        player_targets: 当前玩家目标球ID，['1', '2', ...] 或 ['8']
    
    返回：
        float: 奖励分数
            +50/球（己方进球）, +100（合法黑8）, +10（合法无进球）
            -100（白球进袋）, -500（非法黑8/白球+黑8）, -30（首球/碰库犯规）
    
    规则核心：
        - 清台前：player_targets = ['1'-'7'] 或 ['9'-'15']，黑8不属于任何人
        - 清台后：player_targets = ['8']，黑8成为唯一目标球
    """
    
    # 1. 基本分析
    new_pocketed = [bid for bid, b in shot.balls.items() if b.state.s == 4 and last_state[bid].state.s != 4]
    
    # 根据 player_targets 判断进球归属（黑8只有在清台后才算己方球）
    own_pocketed = [bid for bid in new_pocketed if bid in player_targets]
    enemy_pocketed = [bid for bid in new_pocketed if bid not in player_targets and bid not in ["cue", "8"]]
    
    cue_pocketed = "cue" in new_pocketed
    eight_pocketed = "8" in new_pocketed

    # 2. 分析首球碰撞（定义合法的球ID集合）
    first_contact_ball_id = None
    foul_first_hit = False
    valid_ball_ids = {'1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15'}
    
    for e in shot.events:
        et = str(e.event_type).lower()
        ids = list(e.ids) if hasattr(e, 'ids') else []
        if ('cushion' not in et) and ('pocket' not in et) and ('cue' in ids):
            # 过滤掉 'cue' 和非球对象（如 'cue stick'），只保留合法的球ID
            other_ids = [i for i in ids if i != 'cue' and i in valid_ball_ids]
            if other_ids:
                first_contact_ball_id = other_ids[0]
                break
    
    # 首球犯规判定：完全对齐 player_targets
    if first_contact_ball_id is None:
        # 未击中任何球（但若只剩白球和黑8且已清台，则不算犯规）
        if len(last_state) > 2 or player_targets != ['8']:
            foul_first_hit = True
    else:
        # 首次击打的球必须是 player_targets 中的球
        if first_contact_ball_id not in player_targets:
            foul_first_hit = True
    
    # 3. 分析碰库
    cue_hit_cushion = False
    target_hit_cushion = False
    foul_no_rail = False
    
    for e in shot.events:
        et = str(e.event_type).lower()
        ids = list(e.ids) if hasattr(e, 'ids') else []
        if 'cushion' in et:
            if 'cue' in ids:
                cue_hit_cushion = True
            if first_contact_ball_id is not None and first_contact_ball_id in ids:
                target_hit_cushion = True

    if len(new_pocketed) == 0 and first_contact_ball_id is not None and (not cue_hit_cushion) and (not target_hit_cushion):
        foul_no_rail = True
        
    # 计算奖励分数
    score = 0
    
    if cue_pocketed and eight_pocketed:
        score -= 500
    elif cue_pocketed:
        score -= 100
    elif eight_pocketed:
        is_targeting_eight_ball_legally = (len(player_targets) == 1 and player_targets[0] == "8")
        score += 150 if is_targeting_eight_ball_legally else -500
            
    if foul_first_hit:
        score -= 30
    if foul_no_rail:
        score -= 30
        
    score += len(own_pocketed) * 50
    score -= len(enemy_pocketed) * 20
    
    if score == 0 and not cue_pocketed and not eight_pocketed and not foul_first_hit and not foul_no_rail:
        score = 10
        
    return score

# ============ NewAgentPro: 基于 BasicAgentPro + 安全检查 + 完整候选生成 ============
class NewAgentPro(Agent):
    """基于 BasicAgentPro，加入安全检查机制和完整版候选动作生成
    
    核心特点：
    - 基于 MCTS 的高效搜索（与 BasicAgentPro 一致）
    - 多层安全检查机制
    - 完整版 Ghost Ball 候选生成（带走位优化）
    - 统计功能
    """
    
    def __init__(self,
                 n_simulations=50,       # 仿真次数（与 BasicAgentPro 一致）
                 c_puct=1.414):          # 探索系数
        super().__init__()
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.ball_radius = 0.028575
        
        # 定义噪声水平 (与 BasicAgentPro 保持一致)
        self.sim_noise = {
            'V0': 0.1, 'phi': 0.15, 'theta': 0.1, 'a': 0.005, 'b': 0.005
        }
        
        # 判负原因统计
        self.loss_statistics = {
            'CUE_AND_EIGHT_POCKETED': 0,  # 白球和黑8同时进袋
            'ILLEGAL_EIGHT_POCKETED': 0,  # 误打黑8（己方球未清空时）
            'CUE_POCKETED': 0,            # 白球进袋（交换球权，但可能导致劣势）
            'FOUL_FIRST_HIT': 0,          # 首球犯规
            'FOUL_NO_RAIL': 0,            # 未碰库犯规
            'NO_HIT': 0,                  # 未击中任何球
            'TOTAL_LOSSES': 0             # 总判负次数
        }
        
        print("NewAgentPro (MCTS + 安全检查 + 完整候选生成) 已初始化。")
    
    # ===================== 基础工具函数（与 BasicAgentPro 一致）=====================
    def _calc_angle_degrees(self, v):
        angle = math.degrees(math.atan2(v[1], v[0]))
        return angle % 360

    def _get_ghost_ball_target(self, cue_pos, obj_pos, pocket_pos):
        vec_obj_to_pocket = np.array(pocket_pos) - np.array(obj_pos)
        dist_obj_to_pocket = np.linalg.norm(vec_obj_to_pocket)
        if dist_obj_to_pocket == 0: return 0, 0
        unit_vec = vec_obj_to_pocket / dist_obj_to_pocket
        ghost_pos = np.array(obj_pos) - unit_vec * (2 * self.ball_radius)
        vec_cue_to_ghost = ghost_pos - np.array(cue_pos)
        dist_cue_to_ghost = np.linalg.norm(vec_cue_to_ghost)
        phi = self._calc_angle_degrees(vec_cue_to_ghost)
        return phi, dist_cue_to_ghost
    
    def _is_blocking_path(self, p1, p2, obstacle_pos, safe_dist):
        """检查障碍球是否阻挡路径（2D 投影）"""
        p1 = np.array(p1[:2], dtype=float)
        p2 = np.array(p2[:2], dtype=float)
        p3 = np.array(obstacle_pos[:2], dtype=float)
        
        d = p2 - p1
        len_d = np.linalg.norm(d)
        if len_d == 0:
            return False
        
        t = float(np.dot(p3 - p1, d) / np.dot(d, d))
        t = max(0.0, min(1.0, t))
        closest = p1 + t * d
        
        dist = np.linalg.norm(p3 - closest)
        return dist < safe_dist
    
    def simulate_action(self, balls, table, action):
        """
        [修改点1] 执行带噪声的物理仿真
        让 Agent 意识到由于误差的存在，某些"极限球"是不可打的
        """
        sim_balls = {bid: copy.deepcopy(ball) for bid, ball in balls.items()}
        sim_table = copy.deepcopy(table)
        cue = pt.Cue(cue_ball_id="cue")
        shot = pt.System(table=sim_table, balls=sim_balls, cue=cue)
        
        try:
            # --- 注入高斯噪声 ---
            noisy_V0 = np.clip(action['V0'] + np.random.normal(0, self.sim_noise['V0']), 0.5, 8.0)
            noisy_phi = (action['phi'] + np.random.normal(0, self.sim_noise['phi'])) % 360
            noisy_theta = np.clip(action['theta'] + np.random.normal(0, self.sim_noise['theta']), 0, 90)
            noisy_a = np.clip(action['a'] + np.random.normal(0, self.sim_noise['a']), -0.5, 0.5)
            noisy_b = np.clip(action['b'] + np.random.normal(0, self.sim_noise['b']), -0.5, 0.5)

            cue.set_state(V0=noisy_V0, phi=noisy_phi, theta=noisy_theta, a=noisy_a, b=noisy_b)
            pt.simulate(shot, inplace=True)
            return shot
        except Exception:
            return None
    
    # ===================== 安全检查函数（继承 NewAgent）=====================
    def _check_illegal_eight_ball(self, shot, last_state, my_targets, check_first_contact=True):
        """检查误打黑8规则"""
        non_eight_targets = [bid for bid in my_targets if bid != "8"]
        remaining_non_eight = [bid for bid in non_eight_targets 
                               if bid in last_state 
                               and last_state[bid].state.s != 4]
        
        if len(remaining_non_eight) == 0:
            return {
                'should_reject': False,
                'eight_pocketed': False,
                'first_contact_ball_id': None,
                'first_contact_is_eight': False,
                'remaining_non_eight': []
            }
        
        result = {
            'should_reject': False,
            'eight_pocketed': False,
            'first_contact_ball_id': None,
            'first_contact_is_eight': False,
            'remaining_non_eight': remaining_non_eight
        }
        
        new_pocketed = [bid for bid, b in shot.balls.items() 
                       if b.state.s == 4 and last_state.get(bid) is not None 
                       and last_state[bid].state.s != 4]
        result['eight_pocketed'] = "8" in new_pocketed
        
        if result['eight_pocketed']:
            result['should_reject'] = True
        
        if check_first_contact:
            valid_ball_ids = {'1', '2', '3', '4', '5', '6', '7',
                            '8', '9', '10', '11', '12', '13', '14', '15'}
            for e in shot.events:
                et = str(e.event_type).lower()
                ids = list(e.ids) if hasattr(e, 'ids') else []
                if ('cushion' not in et) and ('pocket' not in et) and ('cue' in ids):
                    other_ids = [i for i in ids if i != 'cue' and i in valid_ball_ids]
                    if other_ids:
                        result['first_contact_ball_id'] = other_ids[0]
                        break
            
            result['first_contact_is_eight'] = (result['first_contact_ball_id'] == "8")
            if result['first_contact_is_eight']:
                result['should_reject'] = True
        
        return result
    
    def _comprehensive_safety_check(self, shot, last_state, my_targets, original_my_targets=None):
        """全面的安全检查"""
        result = {
            'is_safe': True,
            'foul_type': None,
            'details': {}
        }
        
        new_pocketed = [bid for bid, b in shot.balls.items() 
                       if b.state.s == 4 and last_state.get(bid) is not None 
                       and last_state[bid].state.s != 4]
        cue_pocketed = "cue" in new_pocketed
        eight_pocketed = "8" in new_pocketed
        
        targets_for_check = original_my_targets if original_my_targets is not None else my_targets
        non_eight_targets = [bid for bid in targets_for_check if bid != "8"]
        remaining_non_eight = [bid for bid in non_eight_targets 
                               if bid in last_state and last_state[bid].state.s != 4]
        
        # 1. 即时判负：白球+黑8同时进袋
        if cue_pocketed and eight_pocketed:
            result['is_safe'] = False
            result['foul_type'] = 'CUE_AND_EIGHT_POCKETED'
            return result
        
        # 2. 即时判负：误打黑8
        if eight_pocketed and len(remaining_non_eight) > 0:
            result['is_safe'] = False
            result['foul_type'] = 'ILLEGAL_EIGHT_POCKETED'
            return result
        
        # 3. 白球进袋
        if cue_pocketed:
            result['is_safe'] = False
            result['foul_type'] = 'CUE_POCKETED'
            return result
        
        # 4. 未击中任何球
        first_contact_ball_id = None
        valid_ball_ids = {'1', '2', '3', '4', '5', '6', '7',
                        '8', '9', '10', '11', '12', '13', '14', '15'}
        for e in shot.events:
            et = str(e.event_type).lower()
            ids = list(e.ids) if hasattr(e, 'ids') else []
            if ('cushion' not in et) and ('pocket' not in et) and ('cue' in ids):
                other_ids = [i for i in ids if i != 'cue' and i in valid_ball_ids]
                if other_ids:
                    first_contact_ball_id = other_ids[0]
                    break
        
        if first_contact_ball_id is None:
            if len(last_state) > 2:
                result['is_safe'] = False
                result['foul_type'] = 'NO_HIT'
                return result
        
        # 5. 首球犯规
        if first_contact_ball_id is not None:
            if len(remaining_non_eight) > 0:
                if first_contact_ball_id not in targets_for_check:
                    result['is_safe'] = False
                    result['foul_type'] = 'FOUL_FIRST_HIT'
                    return result
            else:
                if first_contact_ball_id != '8':
                    result['is_safe'] = False
                    result['foul_type'] = 'FOUL_FIRST_HIT'
                    return result
        
        # 6. 未碰库犯规
        if len(new_pocketed) == 0 and first_contact_ball_id is not None:
            cue_hit_cushion = False
            target_hit_cushion = False
            for e in shot.events:
                et = str(e.event_type).lower()
                ids = list(e.ids) if hasattr(e, 'ids') else []
                if 'cushion' in et:
                    if 'cue' in ids:
                        cue_hit_cushion = True
                    if first_contact_ball_id in ids:
                        target_hit_cushion = True
            
            if (not cue_hit_cushion) and (not target_hit_cushion):
                result['is_safe'] = False
                result['foul_type'] = 'NO_POCKET_NO_RAIL'
                return result
        
        return result
    
    
    # ===================== 完整版候选动作生成（带走位优化）=====================
    def _generate_ghost_ball_candidates(self, balls, my_targets, table, max_candidates=15, last_state=None):
        """基于 Ghost Ball 物理技巧生成高质量候选击球方案（叠加走位优化）
        
        完整版：包含走位优化逻辑
        """
        if 'cue' not in balls:
            return []
        
        cue_ball = balls['cue']
        cue_pos = np.array(cue_ball.state.rvw[0], dtype=float)
        R = self.ball_radius
        
        remaining_targets = [bid for bid in my_targets if bid in balls and balls[bid].state.s != 4]
        if not remaining_targets:
            return []
        
        only_eight_left = len(remaining_targets) == 1 and remaining_targets[0] == "8"
        candidates = []
        
        for target_id in remaining_targets:
            target_ball = balls[target_id]
            target_pos = np.array(target_ball.state.rvw[0], dtype=float)
            
            for pocket in table.pockets.values():
                pocket_pos = np.array(pocket.center, dtype=float)
                
                t_to_p = pocket_pos - target_pos
                t_to_p[2] = 0.0
                dist_tp = float(np.linalg.norm(t_to_p))
                if dist_tp < 1e-6:
                    continue
                
                dir_tp = t_to_p / dist_tp
                ghost_pos = target_pos - (2.0 * R) * dir_tp
                
                c_to_g = ghost_pos - cue_pos
                c_to_g[2] = 0.0
                dist_cg = float(np.linalg.norm(c_to_g))
                if dist_cg < 1e-6:
                    continue
                
                phi_rad = math.atan2(c_to_g[1], c_to_g[0])
                phi_deg = (math.degrees(phi_rad)) % 360.0
                
                dir_cg = c_to_g / dist_cg
                dot_prod = float(np.dot(dir_cg[:2], dir_tp[:2]))
                dot_prod = max(-1.0, min(1.0, dot_prod))
                cut_angle_rad = math.acos(dot_prod)
                cut_angle_deg = math.degrees(cut_angle_rad)
                
                if cut_angle_deg > 80.0:
                    continue
                
                # 路径遮挡检查
                blocked = False
                for bid, ball in balls.items():
                    if bid in ['cue', target_id] or ball.state.s == 4:
                        continue
                    if self._is_blocking_path(cue_pos, ghost_pos, ball.state.rvw[0], 2.0 * R):
                        blocked = True
                        break
                if blocked:
                    continue
                
                for bid, ball in balls.items():
                    if bid in ['cue', target_id] or ball.state.s == 4:
                        continue
                    if self._is_blocking_path(target_pos, pocket_pos, ball.state.rvw[0], 2.0 * R):
                        blocked = True
                        break
                if blocked:
                    continue
                
                total_dist = dist_cg + dist_tp
                candidates.append({
                    'target_id': target_id,
                    'phi': phi_deg,
                    'dist': total_dist,
                    'cut_angle': cut_angle_deg
                })
        
        if not candidates:
            return []
        
        candidates.sort(key=lambda x: x['cut_angle'] + x['dist'] * 5.0)
        candidates = candidates[:max_candidates]
        
        # 为这些几何上优质的方案配上多档力度和旋转，并通过模拟评估走位
        priors = []
        eight_pos = None
        if "8" in balls and balls["8"].state.s != 4:
            eight_pos = np.array(balls["8"].state.rvw[0][:2], dtype=float)
        
        for cand in candidates:
            phi = cand['phi']
            target_id = cand['target_id']
            
            has_other_targets_after = False
            if target_id != "8" and last_state is not None:
                remaining_after = [bid for bid in my_targets 
                                 if bid != "8" and bid != target_id 
                                 and bid in last_state and last_state[bid].state.s != 4]
                has_other_targets_after = len(remaining_after) > 0
            
            if only_eight_left:
                # 只剩黑8时：使用偏柔的力度，重点评估后退塞+侧旋的组合，避免黑白同时落袋
                speed_candidates = (2.0, 2.5, 3.0)
                # 扩展的旋转组合：后退塞（回旋，b<0）+ 侧旋（a），让白球往回走并控制方向
                spin_combinations = [
                    # 纯后退塞（无侧旋）
                    (0.0, -0.15),  # 无侧旋，中等回旋（后退塞）
                    (0.0, -0.2),   # 无侧旋，较强回旋（后退塞）
                    (0.0, -0.25),  # 无侧旋，强回旋（后退塞）
                    # 后退塞 + 左旋（让白球向右后方走）
                    (-0.1, -0.15),  # 轻微左旋 + 中等回旋
                    (-0.15, -0.2),  # 中等左旋 + 较强回旋
                    (-0.1, -0.2),   # 轻微左旋 + 较强回旋
                    # 后退塞 + 右旋（让白球向左后方走）
                    (0.1, -0.15),   # 轻微右旋 + 中等回旋
                    (0.15, -0.2),   # 中等右旋 + 较强回旋
                    (0.1, -0.2),    # 轻微右旋 + 较强回旋
                ]
            else:
                # 正常阶段：保持原来的三档力度
                speed_candidates = (2.0, 3.5, 5.0)
                # 根据走位需求选择旋转组合
                if has_other_targets_after and eight_pos is not None:
                    # 需要白球远离黑8：尝试侧旋让白球走位更远
                    spin_combinations = [
                        (0.0, 0.0),    # 无旋转（基准）
                        (-0.15, 0.0),  # 左旋，让白球向右偏
                        (0.15, 0.0),   # 右旋，让白球向左偏
                        (-0.1, 0.05),  # 左旋+轻微前旋
                        (0.1, 0.05),   # 右旋+轻微前旋
                    ]
                else:
                    # 不需要特殊走位，保持简单
                    spin_combinations = [(0.0, 0.0)]
            
            # 对每个力度和旋转组合进行模拟评估（使用带噪声的全量模拟验证）
            best_combinations = []
            for V0 in speed_candidates:
                for a_spin, b_spin in spin_combinations:
                    try:
                        # 使用带噪声的模拟（与 BasicAgentPro 一致）
                        action = {
                            'V0': V0,
                            'phi': phi,
                            'theta': 5.0,
                            'a': a_spin,
                            'b': b_spin
                        }
                        shot = self.simulate_action(balls, table, action)
                        if shot is None:
                            continue
                        
                        # 使用 _comprehensive_safety_check 进行全量安全检查
                        if last_state is not None:
                            safety_result = self._comprehensive_safety_check(
                                shot=shot,
                                last_state=last_state,
                                my_targets=my_targets,
                                original_my_targets=my_targets
                            )
                            if not safety_result['is_safe']:
                                continue  # 犯规，跳过
                        
                        # 额外检查：目标球是否进袋（保证准度）
                        new_pocketed = [bid for bid, b in shot.balls.items() 
                                       if b.state.s == 4 and balls[bid].state.s != 4]
                        target_pocketed = target_id in new_pocketed
                        if not target_pocketed:
                            continue  # 目标球未进袋，跳过
                        
                        cue_after = shot.balls.get('cue')
                        if cue_after is None or cue_after.state.s == 4:
                            continue
                        
                        cue_pos_after = np.array(cue_after.state.rvw[0][:2], dtype=float)
                        cue_pos_before = np.array(cue_ball.state.rvw[0][:2], dtype=float)
                        
                        # 评估走位质量
                        position_score = 0.0
                        if only_eight_left:
                            # 黑8时：使用后退塞让白球往回走
                            # 计算击球方向向量（从白球指向目标球）
                            if target_id in balls:
                                target_pos_before = np.array(balls[target_id].state.rvw[0][:2], dtype=float)
                                shot_direction = target_pos_before - cue_pos_before
                                shot_direction_norm = float(np.linalg.norm(shot_direction))
                                if shot_direction_norm > 1e-6:
                                    shot_direction_unit = shot_direction / shot_direction_norm
                                    # 计算白球移动向量
                                    cue_movement = cue_pos_after - cue_pos_before
                                    # 计算白球在击球方向上的投影（负值表示往回走）
                                    projection = float(np.dot(cue_movement, shot_direction_unit))
                                    # 往回走越多越好（负值越大越好）
                                    position_score = projection  # 负值表示往回走，分数越高
                                else:
                                    position_score = 0.0
                            else:
                                position_score = 0.0
                        elif has_other_targets_after and eight_pos is not None:
                            dist_to_eight_after = float(np.linalg.norm(cue_pos_after - eight_pos))
                            dist_to_eight_before = float(np.linalg.norm(cue_pos_before - eight_pos))
                            eight_avoidance_score = dist_to_eight_after - dist_to_eight_before
                            
                            next_target_score = 0.0
                            if last_state is not None:
                                remaining_targets = [bid for bid in my_targets 
                                                   if bid != "8" and bid != target_id 
                                                   and bid in last_state and last_state[bid].state.s != 4]
                                
                                if remaining_targets:
                                    best_next_target = None
                                    best_next_score = float('inf')
                                    best_blocking_count = 0
                                    
                                    for next_target_id in remaining_targets:
                                        if next_target_id not in shot.balls or shot.balls[next_target_id].state.s == 4:
                                            continue
                                        
                                        next_target_pos = np.array(shot.balls[next_target_id].state.rvw[0][:2], dtype=float)
                                        dist_to_next = float(np.linalg.norm(cue_pos_after - next_target_pos))
                                        
                                        blocking_count = 0
                                        for bid, ball in shot.balls.items():
                                            if bid in ['cue', next_target_id, target_id]:
                                                continue
                                            if ball.state.s == 4:
                                                continue
                                            if self._is_blocking_path(cue_pos_after, next_target_pos, ball.state.rvw[0], 2.0 * R):
                                                blocking_count += 1
                                        
                                        ease_score = dist_to_next + blocking_count * 0.5
                                        if blocking_count >= 2:
                                            ease_score += 10.0
                                        
                                        if ease_score < best_next_score:
                                            best_next_score = ease_score
                                            best_next_target = next_target_id
                                            best_blocking_count = blocking_count
                                    
                                    if best_next_target is not None:
                                        next_target_pos = np.array(shot.balls[best_next_target].state.rvw[0][:2], dtype=float)
                                        actual_dist_to_next = float(np.linalg.norm(cue_pos_after - next_target_pos))
                                        
                                        if 0.3 <= actual_dist_to_next <= 0.5:
                                            next_target_score = 15.0
                                        elif actual_dist_to_next < 0.3:
                                            next_target_score = max(0.0, 5.0 - (0.3 - actual_dist_to_next) * 10.0)
                                        elif actual_dist_to_next < 0.8:
                                            next_target_score = max(0.0, 10.0 - (actual_dist_to_next - 0.5) * 10.0)
                                        
                                        if best_blocking_count > 0:
                                            next_target_score *= (1.0 - best_blocking_count * 0.2)
                                            next_target_score = max(0.0, next_target_score)
                            
                            position_score = eight_avoidance_score * 1.0 + next_target_score * 1.5
                        
                        best_combinations.append({
                            'V0': V0,
                            'a': a_spin,
                            'b': b_spin,
                            'position_score': position_score,
                            'target_pocketed': True
                        })
                    except Exception:
                        continue
            
            if best_combinations:
                best_combinations.sort(key=lambda x: x['position_score'], reverse=True)
                for combo in best_combinations[:3]:
                    priors.append({
                        'V0': combo['V0'],
                        'phi': phi,
                        'theta': 5.0,
                        'a': combo['a'],
                        'b': combo['b']
                    })
            else:
                for V0 in speed_candidates[:2]:
                    priors.append({
                        'V0': V0,
                        'phi': phi,
                        'theta': 5.0,
                        'a': 0.0,
                        'b': -0.1 if only_eight_left else 0.0
                    })
        
        return priors
    
    def generate_heuristic_actions(self, balls, my_targets, table):
        """
        生成候选动作列表（完整版：使用完整 Ghost Ball 候选生成）
        """
        actions = []
        
        cue_ball = balls.get('cue')
        if not cue_ball: return [self._random_action()]
        
        # 获取所有目标球的ID
        target_ids = [bid for bid in my_targets if balls[bid].state.s != 4]
        
        if not target_ids:
            target_ids = ['8']
        
        # 使用完整版 Ghost Ball 候选生成（带走位优化）
        last_state_for_positioning = {bid: copy.deepcopy(ball) for bid, ball in balls.items()}
        ghost_priors = self._generate_ghost_ball_candidates(balls, my_targets, table, max_candidates=15, last_state=last_state_for_positioning)
        actions.extend(ghost_priors)
        
        # 补充简单启发式候选（BasicAgentPro 风格）
        cue_pos = cue_ball.state.rvw[0]
        for tid in target_ids[:3]:  # 只考虑前3个目标球
            obj_ball = balls[tid]
            obj_pos = obj_ball.state.rvw[0]
            
            for pocket_id, pocket in list(table.pockets.items())[:2]:  # 只考虑前2个袋口
                pocket_pos = pocket.center
                
                phi_ideal, dist = self._get_ghost_ball_target(cue_pos, obj_pos, pocket_pos)
                
                v_base = 1.5 + dist * 1.5
                v_base = np.clip(v_base, 1.0, 6.0)
                
                actions.append({
                    'V0': v_base, 'phi': phi_ideal, 'theta': 0, 'a': 0, 'b': 0
                })
        
        if len(actions) == 0:
            for _ in range(5):
                actions.append(self._random_action())
        
        random.shuffle(actions)
        return actions[:30]
    
    def decision(self, balls=None, my_targets=None, table=None):
        """决策方法（与 BasicAgentPro 一致，但加入安全检查）"""
        if balls is None: return self._random_action()
        
        # 预处理（与 BasicAgentPro 一致）
        remaining = [bid for bid in my_targets if balls[bid].state.s != 4]
        if len(remaining) == 0: my_targets = ["8"]
        last_state_snapshot = {bid: copy.deepcopy(ball) for bid, ball in balls.items()}
        original_my_targets = my_targets.copy()

        # 生成候选动作（使用完整版）
        candidate_actions = self.generate_heuristic_actions(balls, my_targets, table)
        
        # 快速安全检查候选动作（新增，但只过滤即时判负动作，保持 MCTS 计算不受影响）
        # 策略：只过滤会导致即时判负的动作（白球+黑8同时进袋、误打黑8）
        # 其他犯规让 MCTS 通过奖励函数自己学习，保持与 BasicAgentPro 的计算一致性
        instant_loss_candidates = []  # 会导致即时判负的动作
        other_candidates = []  # 其他动作（包括安全和不安全的非即时判负动作）
        
        for cand in candidate_actions:
            try:
                shot = self.simulate_action(balls, table, cand)
                if shot is None:
                    other_candidates.append(cand)  # 模拟失败也保留，让 MCTS 评估
                    continue
                
                # 只检查即时判负（白球+黑8同时进袋、误打黑8）
                new_pocketed = [bid for bid, b in shot.balls.items() 
                               if b.state.s == 4 and last_state_snapshot.get(bid) is not None 
                               and last_state_snapshot[bid].state.s != 4]
                cue_pocketed = "cue" in new_pocketed
                eight_pocketed = "8" in new_pocketed
                
                # 检查是否会导致即时判负
                is_instant_loss = False
                if cue_pocketed and eight_pocketed:
                    is_instant_loss = True  # 白球+黑8同时进袋
                elif eight_pocketed:
                    # 检查是否误打黑8
                    non_eight_targets = [bid for bid in my_targets if bid != "8"]
                    remaining_non_eight = [bid for bid in non_eight_targets 
                                           if bid in last_state_snapshot 
                                           and last_state_snapshot[bid].state.s != 4]
                    if len(remaining_non_eight) > 0:
                        is_instant_loss = True  # 误打黑8
                
                if is_instant_loss:
                    instant_loss_candidates.append(cand)  # 会导致即时判负，过滤掉
                else:
                    other_candidates.append(cand)  # 其他动作保留，让 MCTS 评估
            except:
                other_candidates.append(cand)  # 异常也保留
        
        # 只使用不会导致即时判负的候选动作
        # 这样 MCTS 可以正常探索和评估，奖励函数会自然惩罚其他犯规
        candidate_actions = other_candidates
        
        # 确保有足够的候选动作（至少10个）
        if len(candidate_actions) < 10 and len(candidate_actions) > 0:
            # 如果候选太少，至少保留现有的
            pass
        elif len(candidate_actions) == 0:
            # 如果所有候选都会导致即时判负，使用随机动作
            return self._random_action()
        
        n_candidates = len(candidate_actions)
        N = np.zeros(n_candidates)
        Q = np.zeros(n_candidates)
        
        # MCTS 循环（与 BasicAgentPro 完全一致）
        for i in range(self.n_simulations):
            # Selection (UCB)
            if i < n_candidates:
                idx = i
            else:
                total_n = np.sum(N)
                ucb_values = (Q / (N + 1e-6)) + self.c_puct * np.sqrt(np.log(total_n + 1) / (N + 1e-6))
                idx = np.argmax(ucb_values)
            
            # Simulation (带噪声)
            shot = self.simulate_action(balls, table, candidate_actions[idx])

            # Evaluation（使用 analyze_shot_for_reward，与 BasicAgentPro 一致）
            if shot is None:
                raw_reward = -500.0
            else:
                raw_reward = analyze_shot_for_reward(shot, last_state_snapshot, my_targets)
            
            # 映射公式: (val - min) / (max - min)
            normalized_reward = (raw_reward - (-500)) / 650.0
            normalized_reward = np.clip(normalized_reward, 0.0, 1.0)

            # Backpropagation
            N[idx] += 1
            Q[idx] += normalized_reward

        # Final Decision（与 BasicAgentPro 一致）
        avg_rewards = Q / (N + 1e-6)
        best_idx = np.argmax(avg_rewards)
        best_action = candidate_actions[best_idx]
        
        # 最终安全检查（新增）
        try:
            shot = self.simulate_action(balls, table, best_action)
            if shot is not None:
                safety_result = self._comprehensive_safety_check(
                    shot=shot,
                    last_state=last_state_snapshot,
                    my_targets=my_targets,
                    original_my_targets=original_my_targets
                )
                if not safety_result['is_safe']:
                    # 如果不安全，尝试选择下一个最佳动作
                    sorted_indices = np.argsort(avg_rewards)[::-1]
                    for idx in sorted_indices[1:5]:  # 检查前5个最佳动作
                        test_action = candidate_actions[idx]
                        test_shot = self.simulate_action(balls, table, test_action)
                        if test_shot is not None:
                            test_safety = self._comprehensive_safety_check(
                                shot=test_shot,
                                last_state=last_state_snapshot,
                                my_targets=my_targets,
                                original_my_targets=original_my_targets
                            )
                            if test_safety['is_safe']:
                                best_action = test_action
                                break
        except:
            pass  # 如果安全检查失败，使用原动作
        
        print(f"[NewAgentPro] Best Avg Score: {avg_rewards[best_idx]:.3f} (Sims: {self.n_simulations})")
        
        return best_action
    
    # ===================== 统计函数（与其他 Agent 保持一致）=====================
    def record_loss_from_step_info(self, step_info, is_instant_loss=False):
        """记录判负原因"""
        white_in = step_info.get('WHITE_BALL_INTO_POCKET', False)
        black_in = step_info.get('BLACK_BALL_INTO_POCKET', False)
        
        if white_in and black_in:
            self.loss_statistics['CUE_AND_EIGHT_POCKETED'] += 1
            self.loss_statistics['TOTAL_LOSSES'] += 1
        elif is_instant_loss and black_in:
            self.loss_statistics['ILLEGAL_EIGHT_POCKETED'] += 1
            self.loss_statistics['TOTAL_LOSSES'] += 1
        elif white_in:
            self.loss_statistics['CUE_POCKETED'] += 1
        elif step_info.get('FOUL_FIRST_HIT', False):
            self.loss_statistics['FOUL_FIRST_HIT'] += 1
        elif step_info.get('NO_POCKET_NO_RAIL', False):
            self.loss_statistics['FOUL_NO_RAIL'] += 1
        elif step_info.get('NO_HIT', False):
            self.loss_statistics['NO_HIT'] += 1
    
    def get_loss_statistics(self):
        """获取判负原因统计"""
        return self.loss_statistics.copy()
    
    def print_loss_statistics(self):
        """打印判负原因统计"""
        stats = self.loss_statistics
        print("\n" + "="*60)
        print("NewAgentPro 判负原因统计:")
        print("="*60)
        print(f"白球和黑8同时进袋 (即时判负): {stats['CUE_AND_EIGHT_POCKETED']}")
        print(f"误打黑8 (即时判负): {stats['ILLEGAL_EIGHT_POCKETED']}")
        print(f"白球进袋: {stats['CUE_POCKETED']}")
        print(f"首球犯规: {stats['FOUL_FIRST_HIT']}")
        print(f"未碰库犯规: {stats['FOUL_NO_RAIL']}")
        print(f"未击中任何球: {stats['NO_HIT']}")
        print(f"总判负次数: {stats['TOTAL_LOSSES']}")
        print("="*60 + "\n")
    
    def reset_statistics(self):
        """重置统计信息"""
        for key in self.loss_statistics:
            self.loss_statistics[key] = 0
