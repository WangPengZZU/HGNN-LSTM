import torch
import random
import numpy as np
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Any


class HypergraphSampler:
    def __init__(self, hyperedge_index, node_labels):
        """
        初始化超图采样器
        
        Args:
            hyperedge_index: torch.Tensor, 形状为(2, E)，第一行是节点索引，第二行是超边索引
            node_labels: List[int] 或 torch.Tensor, 节点类别标签(0/1)
        """
        self.hyperedge_index = hyperedge_index
        self.node_labels = node_labels.tolist() if isinstance(node_labels, torch.Tensor) else node_labels
        self.num_nodes = len(self.node_labels)
        
        # 构建超图结构
        self._build_hypergraph()
        
        # 统计1类节点数量
        self.num_ones = sum(self.node_labels)

    
    def _build_hypergraph(self):
        """构建超图的数据结构"""
        # 节点到超边的映射
        self.node_to_hyperedges = defaultdict(list)
        # 超边到节点的映射
        self.hyperedge_to_nodes = defaultdict(list)
        
        # 解析超边索引
        node_indices = self.hyperedge_index[0].tolist()
        hyperedge_indices = self.hyperedge_index[1].tolist()
        
        for node_idx, hyperedge_idx in zip(node_indices, hyperedge_indices):
            self.node_to_hyperedges[node_idx].append(hyperedge_idx)
            self.hyperedge_to_nodes[hyperedge_idx].append(node_idx)
        
        # 去重
        for hyperedge_idx in self.hyperedge_to_nodes:
            self.hyperedge_to_nodes[hyperedge_idx] = list(set(self.hyperedge_to_nodes[hyperedge_idx]))
        
        # 所有超边索引
        self.hyperedge_indices = list(self.hyperedge_to_nodes.keys())
        
        # 预计算混合超边
        self._precompute_mixed_hyperedges()
    
    def _precompute_mixed_hyperedges(self):
        """预计算混合超边（同时包含0和1的超边）"""
        self.mixed_hyperedges = []
        self.mixed_hyperedges_info = {}  # 存储混合超边的详细信息
        
        for hyperedge_idx in self.hyperedge_indices:
            nodes = self.hyperedge_to_nodes[hyperedge_idx]
            labels = [self.node_labels[node] for node in nodes]
            
            # 计算各类别数量
            num_zeros = labels.count(0)
            num_ones = labels.count(1)
            
            # 检查是否同时包含0和1
            if num_zeros > 0 and num_ones > 0:
                self.mixed_hyperedges.append(hyperedge_idx)
                self.mixed_hyperedges_info[hyperedge_idx] = {
                    'nodes': nodes,
                    'num_zeros': num_zeros,
                    'num_ones': num_ones,
                    'ratio': num_zeros / num_ones if num_ones > 0 else float('inf')
                }
        
    
    def _find_mixed_hyperedge(self, random_select=True, seed=None, prefer_balanced=True):
        """
        找到同时包含0类和1类节点的超边
        
        Args:
            random_select: 是否随机选择混合超边
            seed: 随机种子，用于可重复性
            prefer_balanced: 是否优先选择01比例平衡的超边
        Returns:
            hyperedge_idx: 超边索引
            nodes: 超边中的节点列表
        """
        if seed is not None:
            random.seed(seed)
        
        # 如果没有混合超边
        if not self.mixed_hyperedges:
            return self._fallback_hyperedge_selection()
        
        # 如果有混合超边
        if random_select:
            if prefer_balanced:
                # 优先选择01比例接近1:1的超边
                balanced_hyperedges = []
                for h_idx in self.mixed_hyperedges:
                    info = self.mixed_hyperedges_info[h_idx]
                    ratio = info['ratio']
                    # 比例在0.5到2.0之间认为是平衡的
                    if 0.5 <= ratio <= 2.0:
                        balanced_hyperedges.append(h_idx)
                
                if balanced_hyperedges:
                    hyperedge_idx = random.choice(balanced_hyperedges)
                else:
                    hyperedge_idx = random.choice(self.mixed_hyperedges)
            else:
                # 完全随机选择
                hyperedge_idx = random.choice(self.mixed_hyperedges)
        else:
            # 选择第一个混合超边（原始策略）
            hyperedge_idx = self.mixed_hyperedges[0]
        
        nodes = self.hyperedge_to_nodes[hyperedge_idx]
        return hyperedge_idx, nodes
    
    def _fallback_hyperedge_selection(self):
        """后备策略：选择包含最多1类节点的超边"""
        max_ones = -1
        hyperedge_idx = None
        
        for h_idx in self.hyperedge_indices:
            nodes = self.hyperedge_to_nodes[h_idx]
            labels = [self.node_labels[node] for node in nodes]
            num_ones = sum(labels)
            
            if num_ones > max_ones:
                max_ones = num_ones
                hyperedge_idx = h_idx
        
        if hyperedge_idx is None:
            # 如果还是没有找到，选择第一个超边
            hyperedge_idx = self.hyperedge_indices[0] if self.hyperedge_indices else 0
        
        nodes = self.hyperedge_to_nodes[hyperedge_idx]
        return hyperedge_idx, nodes
    
    def _bfs_expand_with_target(self, start_nodes, target_size, ratio_balance=True, seed=None):
        """
        从初始节点集开始BFS扩展，严格保持目标节点数
        
        Args:
            start_nodes: 初始节点集合
            target_size: 目标节点数
            ratio_balance: 是否平衡01比例
            seed: 随机种子
        Returns:
            采样节点列表
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # 如果起始节点数已经达到或超过目标，则随机选择其中的target_size个
        if len(start_nodes) >= target_size:
            random.shuffle(start_nodes)
            return start_nodes[:target_size]
        
        visited = set(start_nodes)
        queue = deque(start_nodes)
        
        # 统计当前类别的数量
        current_labels = [self.node_labels[node] for node in visited]
        num_ones = sum(current_labels)
        num_zeros = len(visited) - num_ones
        
        # 计算目标类别比例
        target_ones = min(target_size // 2, self.num_ones)
        target_zeros = target_size - target_ones
        
        # 候选节点集合（去重）
        candidate_set = set()
        
        # 扩展直到达到目标节点数
        while len(visited) < target_size:
            # 如果队列为空但有候选节点，将候选节点加入队列
            if not queue and candidate_set:
                # 从候选集中选择节点加入队列
                if ratio_balance:
                    # 根据类别比例选择
                    need_more_zeros = num_zeros < target_zeros
                    need_more_ones = num_ones < target_ones
                    
                    zeros_candidates = [n for n in candidate_set if self.node_labels[n] == 0]
                    ones_candidates = [n for n in candidate_set if self.node_labels[n] == 1]
                    
                    if need_more_zeros and zeros_candidates:
                        selected = random.choice(zeros_candidates)
                    elif need_more_ones and ones_candidates:
                        selected = random.choice(ones_candidates)
                    elif zeros_candidates:
                        selected = random.choice(zeros_candidates)
                    elif ones_candidates:
                        selected = random.choice(ones_candidates)
                    else:
                        selected = random.choice(list(candidate_set))
                else:
                    # 随机选择
                    selected = random.choice(list(candidate_set))
                
                visited.add(selected)
                queue.append(selected)
                candidate_set.remove(selected)
                
                # 更新计数
                if self.node_labels[selected] == 1:
                    num_ones += 1
                else:
                    num_zeros += 1
                
                continue
            
            # 如果队列为空且没有候选节点，则从剩余节点中随机选择
            if not queue and not candidate_set:
                all_nodes = set(range(self.num_nodes))
                remaining_nodes = list(all_nodes - visited)
                
                if not remaining_nodes:
                    break  # 没有更多节点可选
                
                # 选择节点以保持类别平衡
                if ratio_balance and len(visited) < target_size:
                    need_more_zeros = num_zeros < target_zeros
                    need_more_ones = num_ones < target_ones
                    
                    zeros_candidates = [n for n in remaining_nodes if self.node_labels[n] == 0]
                    ones_candidates = [n for n in remaining_nodes if self.node_labels[n] == 1]
                    
                    selected = None
                    
                    if need_more_zeros and zeros_candidates:
                        selected = random.choice(zeros_candidates)
                    elif need_more_ones and ones_candidates:
                        selected = random.choice(ones_candidates)
                    elif zeros_candidates:
                        selected = random.choice(zeros_candidates)
                    elif ones_candidates:
                        selected = random.choice(ones_candidates)
                    
                    if selected is not None:
                        visited.add(selected)
                        queue.append(selected)
                
                continue
            
            # 正常BFS扩展
            current_node = queue.popleft()
            
            # 获取当前节点的所有超边
            for hyperedge_idx in self.node_to_hyperedges[current_node]:
                # 获取超边中的所有节点
                for neighbor in self.hyperedge_to_nodes[hyperedge_idx]:
                    if neighbor not in visited:
                        candidate_set.add(neighbor)
        
        # 如果还未达到目标节点数，从候选集中添加
        while len(visited) < target_size and candidate_set:
            # 根据类别平衡选择
            if ratio_balance:
                need_more_zeros = num_zeros < target_zeros
                need_more_ones = num_ones < target_ones
                
                zeros_candidates = [n for n in candidate_set if self.node_labels[n] == 0]
                ones_candidates = [n for n in candidate_set if self.node_labels[n] == 1]
                
                selected = None
                
                if need_more_zeros and zeros_candidates:
                    selected = random.choice(zeros_candidates)
                elif need_more_ones and ones_candidates:
                    selected = random.choice(ones_candidates)
                elif zeros_candidates:
                    selected = random.choice(zeros_candidates)
                elif ones_candidates:
                    selected = random.choice(ones_candidates)
            else:
                selected = random.choice(list(candidate_set))
            
            if selected:
                visited.add(selected)
                candidate_set.remove(selected)
                
                if self.node_labels[selected] == 1:
                    num_ones += 1
                else:
                    num_zeros += 1
        
        # 如果仍然未达到目标节点数，从剩余节点中随机添加
        if len(visited) < target_size:
            all_nodes = set(range(self.num_nodes))
            remaining_nodes = list(all_nodes - visited)
            random.shuffle(remaining_nodes)
            
            for node in remaining_nodes:
                if len(visited) >= target_size:
                    break
                visited.add(node)
        
        # 最终确保严格等于目标节点数
        if len(visited) > target_size:
            # 随机移除多余的节点，同时尽量保持类别平衡
            visited_list = list(visited)
            random.shuffle(visited_list)
            
            # 统计当前各类别数量
            current_labels = [self.node_labels[node] for node in visited_list]
            current_ones = sum(current_labels)
            current_zeros = len(visited_list) - current_ones
            
            # 计算需要保留的各类别数量
            keep_ones = min(current_ones, target_size // 2)
            keep_zeros = target_size - keep_ones
            
            # 分离各类别节点
            ones_indices = [i for i, node in enumerate(visited_list) if self.node_labels[node] == 1]
            zeros_indices = [i for i, node in enumerate(visited_list) if self.node_labels[node] == 0]
            
            # 随机选择要保留的节点
            random.shuffle(ones_indices)
            random.shuffle(zeros_indices)
            
            # 选择要保留的节点索引
            keep_indices = ones_indices[:keep_ones] + zeros_indices[:keep_zeros]
            visited = {visited_list[i] for i in keep_indices}
        
        return list(visited)
    
    def _ensure_connectivity_with_target(self, nodes, target_size, seed=None):
        """
        确保节点集连通，并严格保持目标节点数
        
        Args:
            nodes: 节点列表
            target_size: 目标节点数
            seed: 随机种子
        Returns:
            连通的节点列表，数量等于target_size
        """
        if seed is not None:
            random.seed(seed)
        
        if not nodes or target_size <= 0:
            return []
        
        # 如果节点数已经等于目标数，直接返回
        if len(nodes) == target_size:
            return nodes
        
        # 构建节点之间的连接关系
        node_set = set(nodes)
        adj_list = defaultdict(set)
        
        # 找到所有包含采样节点的超边
        relevant_hyperedges = set()
        for node in node_set:
            relevant_hyperedges.update(self.node_to_hyperedges[node])
        
        # 构建连通图
        for hyperedge_idx in relevant_hyperedges:
            nodes_in_hyperedge = set(self.hyperedge_to_nodes[hyperedge_idx])
            nodes_in_set = nodes_in_hyperedge & node_set
            
            nodes_list = list(nodes_in_set)
            for i in range(len(nodes_list)):
                for j in range(i + 1, len(nodes_list)):
                    adj_list[nodes_list[i]].add(nodes_list[j])
                    adj_list[nodes_list[j]].add(nodes_list[i])
        
        # 找到最大的连通分量
        visited = set()
        largest_component = []
        
        for node in nodes:
            if node not in visited:
                # BFS遍历当前连通分量
                component = []
                queue = deque([node])
                visited.add(node)
                
                while queue:
                    current = queue.popleft()
                    component.append(current)
                    
                    for neighbor in adj_list[current]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
                
                # 更新最大连通分量
                if len(component) > len(largest_component):
                    largest_component = component
        
        # 如果最大连通分量的大小正好是目标大小
        if len(largest_component) == target_size:
            return largest_component
        
        # 如果最大连通分量大于目标大小，需要裁剪
        if len(largest_component) > target_size:
            # 从最大连通分量中裁剪到目标大小
            # 使用BFS顺序确保连通性
            visited_bfs = set()
            result = []
            queue = deque([largest_component[0]])
            
            while queue and len(result) < target_size:
                current = queue.popleft()
                if current not in visited_bfs:
                    visited_bfs.add(current)
                    result.append(current)
                    
                    # 添加邻居到队列
                    for neighbor in adj_list[current]:
                        if neighbor in largest_component and neighbor not in visited_bfs:
                            queue.append(neighbor)
            
            return result
        
        # 如果最大连通分量小于目标大小，需要扩展
        if len(largest_component) < target_size:
            # 从与最大连通分量相连的节点中扩展
            result = largest_component.copy()
            frontier = set()
            
            # 找到与最大连通分量相连的边界节点
            for node in largest_component:
                for neighbor in adj_list[node]:
                    if neighbor in node_set and neighbor not in result:
                        frontier.add(neighbor)
            
            frontier = list(frontier)
            random.shuffle(frontier)
            
            # 添加边界节点直到达到目标大小
            for node in frontier:
                if len(result) >= target_size:
                    break
                result.append(node)
            
            # 如果仍然不足，从剩余节点中添加
            if len(result) < target_size:
                remaining = list(node_set - set(result))
                random.shuffle(remaining)
                
                for node in remaining:
                    if len(result) >= target_size:
                        break
                    result.append(node)
            
            # 如果仍然不足，从整个图中添加
            if len(result) < target_size:
                all_nodes = set(range(self.num_nodes))
                remaining = list(all_nodes - set(result))
                random.shuffle(remaining)
                
                for node in remaining:
                    if len(result) >= target_size:
                        break
                    result.append(node)
            
            return result
        
        return nodes
    
    def _adjust_to_target_size(self, nodes, target_size, seed=None):
        """
        调整节点列表到目标大小，保持类别平衡和连通性
        
        Args:
            nodes: 节点列表
            target_size: 目标节点数
            seed: 随机种子
        Returns:
            调整后的节点列表，数量等于target_size
        """
        if seed is not None:
            random.seed(seed)
        
        # 如果节点数正好等于目标数，直接返回
        if len(nodes) == target_size:
            return nodes
        
        # 如果节点数大于目标数，需要裁剪
        if len(nodes) > target_size:
            # 先确保连通性，然后裁剪
            connected_nodes = self._ensure_connectivity_with_target(nodes, target_size, seed)
            
            # 如果连通节点数等于目标数，返回
            if len(connected_nodes) == target_size:
                return connected_nodes
            
            # 如果连通节点数大于目标数，进一步裁剪
            if len(connected_nodes) > target_size:
                # 按BFS顺序裁剪，保持连通性
                visited = set()
                result = []
                queue = deque([connected_nodes[0]])
                
                while queue and len(result) < target_size:
                    current = queue.popleft()
                    if current not in visited:
                        visited.add(current)
                        result.append(current)
                        
                        # 添加当前节点的邻居到队列
                        for neighbor in self._get_neighbors_in_set(current, set(connected_nodes)):
                            if neighbor not in visited:
                                queue.append(neighbor)
                
                return result
        
        # 如果节点数小于目标数，需要扩展
        if len(nodes) < target_size:
            # 先确保当前节点集连通
            current_set = set(nodes)
            
            # 找到与当前节点集相连的边界节点
            frontier = set()
            for node in current_set:
                for hyperedge_idx in self.node_to_hyperedges[node]:
                    for neighbor in self.hyperedge_to_nodes[hyperedge_idx]:
                        if neighbor not in current_set:
                            frontier.add(neighbor)
            
            frontier_list = list(frontier)
            random.shuffle(frontier_list)
            
            result = nodes.copy()
            
            # 添加边界节点直到达到目标大小或没有更多边界节点
            for node in frontier_list:
                if len(result) >= target_size:
                    break
                result.append(node)
            
            # 如果仍然不足，从剩余节点中随机添加
            if len(result) < target_size:
                all_nodes = set(range(self.num_nodes))
                remaining = list(all_nodes - set(result))
                random.shuffle(remaining)
                
                for node in remaining:
                    if len(result) >= target_size:
                        break
                    result.append(node)
            
            # 确保最终大小严格等于目标数
            if len(result) > target_size:
                result = result[:target_size]
            
            return result
        
        return nodes
    
    def _get_neighbors_in_set(self, node, node_set):
        """获取节点在指定节点集中的邻居"""
        neighbors = set()
        for hyperedge_idx in self.node_to_hyperedges[node]:
            for neighbor in self.hyperedge_to_nodes[hyperedge_idx]:
                if neighbor in node_set and neighbor != node:
                    neighbors.add(neighbor)
        return list(neighbors)
    
    def sample(self, target_size=2000, seed=None, return_stats=False):
        """
        执行采样，确保采样节点数严格等于目标大小
        
        Args:
            target_size: 目标节点数，默认为2000
            seed: 随机种子
            return_stats: 是否返回统计信息
        Returns:
            sampled_nodes: 采样节点的索引列表，数量严格等于target_size
            如果return_stats为True，返回(sampled_nodes, stats)
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        

        
        # 情况1: 1类节点少于1000
        if self.num_ones < 1000:

            # 选择所有1类节点
            one_nodes = [i for i, label in enumerate(self.node_labels) if label == 1]
            
            # 如果需要更多节点，添加0类节点
            if len(one_nodes) < target_size:
                zero_nodes = [i for i, label in enumerate(self.node_labels) if label == 0]
                random.shuffle(zero_nodes)
                
                # 计算需要添加的0类节点数量
                needed_zeros = target_size - len(one_nodes)
                selected_zeros = zero_nodes[:needed_zeros]
                
                # 合并节点
                sampled_nodes = one_nodes + selected_zeros
            else:
                # 如果1类节点已经足够，随机选择其中的target_size个
                random.shuffle(one_nodes)
                sampled_nodes = one_nodes[:target_size]
        
        # 情况2: 1类节点大于等于1000
        else:
            # 找到同时包含0和1的超边（随机选择）
            hyperedge_idx, start_nodes = self._find_mixed_hyperedge(
                random_select=True, 
                seed=seed,
                prefer_balanced=True
            )
            
            if hyperedge_idx is None:
                raise ValueError("No suitable hyperedge found")
            
            
            # 从该超边开始扩展，确保严格的目标节点数
            sampled_nodes = self._bfs_expand_with_target(
                start_nodes, 
                target_size, 
                ratio_balance=True, 
                seed=seed
            )
        
        # 确保节点数严格等于目标数
        if len(sampled_nodes) != target_size:
            sampled_nodes = self._adjust_to_target_size(sampled_nodes, target_size, seed)
        
        # 确保连通性
        connected_nodes = self._ensure_connectivity_with_target(sampled_nodes, target_size, seed)
        
        # 最终确保严格等于目标节点数
        if len(connected_nodes) != target_size:
            connected_nodes = connected_nodes[:target_size] if len(connected_nodes) > target_size else connected_nodes
            
            # 如果不足，从剩余节点中补充
            if len(connected_nodes) < target_size:
                all_nodes = set(range(self.num_nodes))
                remaining = list(all_nodes - set(connected_nodes))
                random.shuffle(remaining)
                
                for node in remaining:
                    if len(connected_nodes) >= target_size:
                        break
                    connected_nodes.append(node)
        
        # 统计最终采样的类别分布
        final_labels = [self.node_labels[node] for node in connected_nodes]
        final_ones = sum(final_labels)
        final_zeros = len(connected_nodes) - final_ones
        
        
        # 验证节点数严格等于目标数
        assert len(connected_nodes) == target_size, f"Sampled {len(connected_nodes)} nodes, expected {target_size}"
        
        stats = {
            "total_nodes": len(connected_nodes),
            "ratio": final_zeros / max(1, final_ones),
            "connected": self._check_connectivity(connected_nodes),
        }
        
        if return_stats:
            return connected_nodes, stats
        return connected_nodes
    
    def _check_connectivity(self, nodes):
        """检查节点集的连通性"""
        if len(nodes) <= 1:
            return True
        
        node_set = set(nodes)
        
        # 构建连接关系
        adj_list = defaultdict(set)
        relevant_hyperedges = set()
        
        for node in node_set:
            relevant_hyperedges.update(self.node_to_hyperedges[node])
        
        for hyperedge_idx in relevant_hyperedges:
            nodes_in_hyperedge = set(self.hyperedge_to_nodes[hyperedge_idx])
            nodes_in_set = nodes_in_hyperedge & node_set
            
            nodes_list = list(nodes_in_set)
            for i in range(len(nodes_list)):
                for j in range(i + 1, len(nodes_list)):
                    adj_list[nodes_list[i]].add(nodes_list[j])
                    adj_list[nodes_list[j]].add(nodes_list[i])
        
        # BFS检查连通性
        start_node = nodes[0]
        visited = set([start_node])
        queue = deque([start_node])
        
        while queue:
            current = queue.popleft()
            for neighbor in adj_list[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        return len(visited) == len(node_set)
    
    def batch_sample(self, num_samples=4, target_size=2000, base_seed=42):
        """
        批量采样多个不同的子图，确保每个子图节点数严格等于目标大小
        
        Args:
            num_samples: 采样子图数量
            target_size: 每个子图的目标节点数
            base_seed: 基础随机种子
        Returns:
            List[Dict]: 每个元素是一个包含子图信息的字典
        """
        
        samples = []
        
        for i in range(num_samples):
            
            # 使用不同的随机种子确保不同的采样结果
            seed = base_seed + i * 1000
            
            # 执行采样
            sampled_nodes, stats = self.sample(
                target_size=target_size, 
                seed=seed, 
                return_stats=True
            )
            
            # 验证节点数
            assert len(sampled_nodes) == target_size, f"Subgraph {i+1} has {len(sampled_nodes)} nodes, expected {target_size}"
            
            # 构建子图信息
            subgraph_info = {
                "subgraph_id": i + 1,
                "seed": seed,
                "node_indices": sampled_nodes,  # 原图节点序号
                "node_labels": [self.node_labels[node] for node in sampled_nodes],
                "stats": stats,
                "hypergraph": self.get_sampled_hypergraph(sampled_nodes)  # 包含新的超边索引和节点标签
            }
            
            samples.append(subgraph_info)
                
        # 分析结果
        #self._analyze_batch_results(samples, target_size)
        
        return samples
    
    def _analyze_batch_results(self, samples, target_size):
        """分析批量采样结果"""
        
        # 计算所有子图之间的重叠度
        overlap_matrix = np.zeros((len(samples), len(samples)))
        
        for i in range(len(samples)):
            for j in range(len(samples)):
                if i == j:
                    overlap_matrix[i, j] = 1.0
                else:
                    nodes_i = set(samples[i]["node_indices"])
                    nodes_j = set(samples[j]["node_indices"])
                    
                    intersection = nodes_i & nodes_j
                    union = nodes_i | nodes_j
                    
                    jaccard = len(intersection) / len(union) if union else 0
                    overlap_matrix[i, j] = jaccard
        
        print("\nJaccard Similarity Matrix:")
        for i in range(len(samples)):
            row_str = " ".join([f"{overlap_matrix[i, j]:.3f}" for j in range(len(samples))])
            print(f"Subgraph {i+1}: {row_str}")
        
        # 计算平均重叠度
        mask = np.ones(overlap_matrix.shape, dtype=bool)
        np.fill_diagonal(mask, False)
        avg_overlap = overlap_matrix[mask].mean()
        
        print(f"\nAverage overlap between different subgraphs: {avg_overlap:.3f}")
        
        # 检查节点覆盖率
        all_sampled_nodes = set()
        for sample in samples:
            all_sampled_nodes.update(sample["node_indices"])
        
        coverage = len(all_sampled_nodes) / self.num_nodes
        print(f"Total unique nodes sampled: {len(all_sampled_nodes)} / {self.num_nodes} ({coverage:.2%})")
        
        # 验证所有子图都达到目标大小
        all_correct_size = all(len(sample["node_indices"]) == target_size for sample in samples)
        print(f"All subgraphs have exact target size: {'✓' if all_correct_size else '✗'}")
    
    def get_sampled_hypergraph(self, sampled_nodes):
        """
        获取采样后的超图结构
        
        Args:
            sampled_nodes: 采样节点列表
        Returns:
            Dict: 包含新的超图结构
        """
        sampled_set = set(sampled_nodes)
        node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sampled_nodes)}
        
        # 构建新的超边索引
        new_hyperedge_indices = []
        new_node_indices = []
        
        # 只保留包含至少一个采样节点的超边
        for hyperedge_idx in self.hyperedge_indices:
            nodes = self.hyperedge_to_nodes[hyperedge_idx]
            # 找到在采样集中的节点
            sampled_in_hyperedge = [node for node in nodes if node in sampled_set]
            
            # 如果超边中至少有一个采样节点，保留该超边
            if sampled_in_hyperedge:
                for node in sampled_in_hyperedge:
                    new_node_indices.append(node_mapping[node])
                    new_hyperedge_indices.append(hyperedge_idx)
        
        if not new_hyperedge_indices:
            # 如果没有超边，创建一个空的超图
            new_hyperedge_index = torch.zeros((2, 0), dtype=torch.long)
        else:
            # 重新映射超边索引，使其连续
            unique_hyperedge_indices = list(set(new_hyperedge_indices))
            hyperedge_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(unique_hyperedge_indices)}
            
            # 应用超边映射
            mapped_hyperedge_indices = [hyperedge_mapping[idx] for idx in new_hyperedge_indices]
            
            new_hyperedge_index = torch.tensor([new_node_indices, mapped_hyperedge_indices], dtype=torch.long)
        
        new_node_labels = [self.node_labels[node] for node in sampled_nodes]
        
        return {
            "hyperedge_index": new_hyperedge_index,
            "node_labels": new_node_labels,
            "node_mapping": node_mapping,  # 新节点索引到原节点索引的映射
            "original_node_indices": sampled_nodes,  # 原图节点序号列表
        }

