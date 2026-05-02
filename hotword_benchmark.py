#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
FunASR 热词模型横向测评脚本
对比三种热词模型：
1. paraformer（原生热词）
2. seaco_paraformer（训练热词）
3. contextual_paraformer（上下文编码热词）
"""

import os
import sys
import time
import json
import statistics
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from collections import defaultdict

import numpy as np
import torch

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告: matplotlib未安装，将无法生成可视化图表")

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("警告: psutil未安装，将无法监控CPU内存使用")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from funasr import AutoModel


@dataclass
class ModelResult:
    model_name: str
    text: str = ""
    inference_times: List[float] = field(default_factory=list)
    cpu_memory: List[float] = field(default_factory=list)
    gpu_memory: List[float] = field(default_factory=list)
    exact_matches: int = 0
    partial_matches: int = 0
    total_hotwords: int = 0


class HotwordBenchmark:
    """热词模型测评类"""
    
    def __init__(
        self,
        audio_path: str,
        hotwords: List[str],
        device: str = "cpu",
        repeat: int = 10,
    ):
        """
        初始化测评器
        
        Args:
            audio_path: 测试音频路径
            hotwords: 目标热词列表
            device: 推理设备 (cpu/cuda)
            repeat: 重复推理次数
        """
        self.audio_path = audio_path
        self.hotwords = hotwords
        self.device = device
        self.repeat = repeat
        self.results: Dict[str, ModelResult] = {}
        
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        self.model_configs = {
            "paraformer": {
                "model": "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                "description": "原生热词 - 基础Paraformer模型",
            },
            "seaco_paraformer": {
                "model": "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                "description": "训练热词 - SeACo-Paraformer模型",
            },
            "contextual_paraformer": {
                "model": "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
                "description": "上下文编码热词 - Contextual-Paraformer模型 (第一代热词方案)",
            },
        }
    
    def get_memory_usage(self) -> Dict[str, float]:
        """获取当前内存使用情况"""
        memory_info = {
            "cpu_rss": 0.0,
            "cpu_vms": 0.0,
        }
        
        if HAS_PSUTIL:
            import psutil
            process = psutil.Process()
            memory_info["cpu_rss"] = process.memory_info().rss / (1024 * 1024)
            memory_info["cpu_vms"] = process.memory_info().vms / (1024 * 1024)
        
        if self.device == "cuda" and torch.cuda.is_available():
            memory_info["gpu_allocated"] = torch.cuda.memory_allocated() / (1024 * 1024)
            memory_info["gpu_reserved"] = torch.cuda.memory_reserved() / (1024 * 1024)
        
        return memory_info
    
    def calculate_hotword_accuracy(self, text: str) -> Dict[str, Any]:
        """
        计算热词识别准确率
        
        Args:
            text: 识别结果文本
            
        Returns:
            包含精确匹配和部分匹配信息的字典
        """
        exact_matches = 0
        partial_matches = 0
        matched_hotwords = []
        partial_matched_hotwords = []
        
        for hotword in self.hotwords:
            if hotword in text:
                exact_matches += 1
                matched_hotwords.append(hotword)
            else:
                for i in range(len(hotword) - 1):
                    sub_word = hotword[i:i+2]
                    if sub_word in text and sub_word not in matched_hotwords:
                        partial_matches += 1
                        partial_matched_hotwords.append((hotword, sub_word))
                        break
        
        return {
            "exact_matches": exact_matches,
            "partial_matches": partial_matches,
            "total_hotwords": len(self.hotwords),
            "exact_accuracy": exact_matches / len(self.hotwords) if self.hotwords else 0.0,
            "partial_accuracy": (exact_matches + partial_matches * 0.5) / len(self.hotwords) if self.hotwords else 0.0,
            "matched_hotwords": matched_hotwords,
            "partial_matched_hotwords": partial_matched_hotwords,
        }
    
    def run_inference(
        self,
        model_name: str,
        model_config: Dict[str, str],
    ) -> ModelResult:
        """
        运行单个模型的推理测试
        
        Args:
            model_name: 模型名称
            model_config: 模型配置
            
        Returns:
            模型测试结果
        """
        print(f"\n{'='*60}")
        print(f"测试模型: {model_name}")
        print(f"模型描述: {model_config['description']}")
        print(f"{'='*60}")
        
        result = ModelResult(model_name=model_name)
        result.total_hotwords = len(self.hotwords)
        
        hotword_str = " ".join(self.hotwords)
        
        print(f"加载模型: {model_config['model']}...")
        load_start = time.perf_counter()
        
        model = AutoModel(
            model=model_config["model"],
            device=self.device,
            ncpu=4,
        )
        
        load_time = time.perf_counter() - load_start
        print(f"模型加载完成，耗时: {load_time:.2f}秒")
        
        print(f"热词列表: {self.hotwords}")
        print(f"开始推理测试 (重复 {self.repeat} 次)...")
        
        recognized_text = ""
        
        for i in range(self.repeat):
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            mem_before = self.get_memory_usage()
            
            start_time = time.perf_counter()
            
            if model_name == "seaco_paraformer":
                res = model.generate(
                    input=self.audio_path,
                    hotword=hotword_str,
                    batch_size=1,
                )
            elif model_name == "contextual_paraformer":
                res = model.generate(
                    input=self.audio_path,
                    hotword=hotword_str,
                    clas_scale=1.0,
                    batch_size=1,
                )
            else:
                res = model.generate(
                    input=self.audio_path,
                    batch_size=1,
                )
            
            inference_time = time.perf_counter() - start_time
            mem_after = self.get_memory_usage()
            
            result.inference_times.append(inference_time)
            result.cpu_memory.append(mem_after["cpu_rss"] - mem_before["cpu_rss"])
            
            if self.device == "cuda" and "gpu_allocated" in mem_after:
                result.gpu_memory.append(mem_after["gpu_allocated"] - mem_before.get("gpu_allocated", 0))
            
            if res and len(res) > 0:
                recognized_text = res[0].get("text", "")
                result.text = recognized_text
                
                accuracy = self.calculate_hotword_accuracy(recognized_text)
                result.exact_matches = accuracy["exact_matches"]
                result.partial_matches = accuracy["partial_matches"]
            
            progress = (i + 1) / self.repeat * 100
            print(f"  第 {i+1}/{self.repeat} 次推理: {inference_time:.3f}秒, 文本: {recognized_text[:50]}...")
        
        del model
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.results[model_name] = result
        self._print_model_result(result)
        
        return result
    
    def _print_model_result(self, result: ModelResult):
        """打印单个模型的结果"""
        if not result.inference_times:
            return
        
        avg_time = statistics.mean(result.inference_times)
        std_time = statistics.stdev(result.inference_times) if len(result.inference_times) > 1 else 0.0
        
        exact_acc = result.exact_matches / result.total_hotwords if result.total_hotwords > 0 else 0.0
        partial_acc = (result.exact_matches + result.partial_matches * 0.5) / result.total_hotwords if result.total_hotwords > 0 else 0.0
        
        print(f"\n--- {result.model_name} 结果 ---")
        print(f"识别文本: {result.text}")
        print(f"热词精确匹配: {result.exact_matches}/{result.total_hotwords} ({exact_acc*100:.1f}%)")
        print(f"热词部分匹配: {result.partial_matches} (加权准确率: {partial_acc*100:.1f}%)")
        print(f"推理时间: 平均 {avg_time:.3f}秒, 标准差 ±{std_time:.3f}秒")
        
        if result.cpu_memory:
            avg_cpu_mem = statistics.mean(result.cpu_memory)
            print(f"CPU内存增量: 平均 {avg_cpu_mem:.2f} MB")
        
        if result.gpu_memory:
            avg_gpu_mem = statistics.mean(result.gpu_memory)
            print(f"GPU内存增量: 平均 {avg_gpu_mem:.2f} MB")
    
    def run_all(self) -> Dict[str, ModelResult]:
        """运行所有模型的测评"""
        print(f"\n{'#'*60}")
        print(f"FunASR 热词模型横向测评")
        print(f"{'#'*60}")
        print(f"\n测试配置:")
        print(f"  音频文件: {self.audio_path}")
        print(f"  目标热词: {self.hotwords}")
        print(f"  推理设备: {self.device}")
        print(f"  重复次数: {self.repeat}")
        
        for model_name, model_config in self.model_configs.items():
            try:
                self.run_inference(model_name, model_config)
            except Exception as e:
                print(f"错误: 测试 {model_name} 时发生异常: {e}")
                import traceback
                traceback.print_exc()
        
        self._generate_comparison_report()
        
        if HAS_MATPLOTLIB:
            self._generate_charts()
        
        self._generate_conclusion()
        
        return self.results
    
    def _generate_comparison_report(self):
        """生成对比报告"""
        print(f"\n{'='*60}")
        print(f"综合对比报告")
        print(f"{'='*60}")
        
        headers = ["模型", "精确匹配率", "部分匹配率", "平均推理时间", "时间标准差", "CPU内存", "GPU内存"]
        row_format = "{:<25} {:<12} {:<12} {:<15} {:<12} {:<12} {:<12}"
        
        print(f"\n{row_format.format(*headers)}")
        print("-" * 100)
        
        for model_name, result in self.results.items():
            if not result.inference_times:
                continue
            
            exact_acc = result.exact_matches / result.total_hotwords * 100 if result.total_hotwords > 0 else 0.0
            partial_acc = (result.exact_matches + result.partial_matches * 0.5) / result.total_hotwords * 100 if result.total_hotwords > 0 else 0.0
            avg_time = statistics.mean(result.inference_times)
            std_time = statistics.stdev(result.inference_times) if len(result.inference_times) > 1 else 0.0
            avg_cpu = statistics.mean(result.cpu_memory) if result.cpu_memory else 0.0
            avg_gpu = statistics.mean(result.gpu_memory) if result.gpu_memory else 0.0
            
            print(row_format.format(
                model_name,
                f"{exact_acc:.1f}%",
                f"{partial_acc:.1f}%",
                f"{avg_time:.3f}s",
                f"±{std_time:.3f}s",
                f"{avg_cpu:.1f}MB",
                f"{avg_gpu:.1f}MB" if avg_gpu > 0 else "N/A",
            ))
        
        print("\n" + "="*60)
        print("各模型识别文本对比:")
        print("="*60)
        for model_name, result in self.results.items():
            print(f"\n[{model_name}]:")
            print(f"  {result.text}")
    
    def _generate_charts(self):
        """生成可视化图表"""
        print(f"\n{'='*60}")
        print(f"生成可视化图表...")
        print(f"{'='*60}")
        
        model_names = list(self.results.keys())
        if not model_names:
            return
        
        exact_accs = []
        partial_accs = []
        avg_times = []
        std_times = []
        cpu_mems = []
        gpu_mems = []
        
        for name in model_names:
            result = self.results[name]
            exact_accs.append(result.exact_matches / result.total_hotwords * 100 if result.total_hotwords > 0 else 0.0)
            partial_accs.append((result.exact_matches + result.partial_matches * 0.5) / result.total_hotwords * 100 if result.total_hotwords > 0 else 0.0)
            avg_times.append(statistics.mean(result.inference_times) if result.inference_times else 0.0)
            std_times.append(statistics.stdev(result.inference_times) if len(result.inference_times) > 1 else 0.0)
            cpu_mems.append(statistics.mean(result.cpu_memory) if result.cpu_memory else 0.0)
            gpu_mems.append(statistics.mean(result.gpu_memory) if result.gpu_memory else 0.0)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('FunASR 热词模型横向测评', fontsize=16, fontweight='bold')
        
        ax1 = axes[0, 0]
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, exact_accs, width, label='精确匹配率', color='#2E86AB')
        bars2 = ax1.bar(x + width/2, partial_accs, width, label='部分匹配率', color='#A23B72')
        
        ax1.set_ylabel('准确率 (%)')
        ax1.set_title('热词识别准确率对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=15)
        ax1.legend()
        ax1.set_ylim(0, 110)
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.annotate(f'{height:.1f}%',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom')
        
        ax2 = axes[0, 1]
        bars3 = ax2.bar(model_names, avg_times, color='#F18F01', yerr=std_times, capsize=5)
        ax2.set_ylabel('时间 (秒)')
        ax2.set_title('推理时间对比 (平均值±标准差)')
        ax2.set_xticklabels(model_names, rotation=15)
        
        for bar in bars3:
            height = bar.get_height()
            ax2.annotate(f'{height:.3f}s',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')
        
        ax3 = axes[1, 0]
        bars4 = ax3.bar(model_names, cpu_mems, color='#31A354')
        ax3.set_ylabel('内存 (MB)')
        ax3.set_title('CPU内存占用对比')
        ax3.set_xticklabels(model_names, rotation=15)
        
        for bar in bars4:
            height = bar.get_height()
            ax3.annotate(f'{height:.1f}MB',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')
        
        ax4 = axes[1, 1]
        if any(g > 0 for g in gpu_mems):
            bars5 = ax4.bar(model_names, gpu_mems, color='#756BB1')
            ax4.set_ylabel('内存 (MB)')
            ax4.set_title('GPU内存占用对比')
            ax4.set_xticklabels(model_names, rotation=15)
            
            for bar in bars5:
                height = bar.get_height()
                ax4.annotate(f'{height:.1f}MB',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom')
        else:
            ax4.text(0.5, 0.5, '无GPU内存数据\n(使用CPU推理)', 
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax4.transAxes, fontsize=12)
            ax4.set_title('GPU内存占用')
            ax4.set_xticks([])
        
        plt.tight_layout()
        
        chart_path = 'hotword_benchmark_charts.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存至: {chart_path}")
        plt.close()
    
    def _generate_conclusion(self):
        """生成测评结论"""
        print(f"\n{'#'*60}")
        print(f"测评结论")
        print(f"{'#'*60}")
        
        if not self.results:
            print("没有可用的测试结果")
            return
        
        print("""
一、三种热词模型机制说明
=========================

【模型演进关系】
FunASR 热词模型经历了三代演进：
- 第一代: contextual_paraformer (基于CLAS)
- 第三代: seaco_paraformer (基于SeACo，推荐使用)

1. paraformer (基础模型 - 无热词定制)
   - 机制: 基础的Paraformer模型，依赖模型本身的泛化能力识别热词
   - 特点: 无需额外热词处理，推理速度快，但对特定热词的召回率较低
   - 适用场景: 通用语音识别，热词不明确或频繁变化的场景
   - 模型: iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch

2. seaco_paraformer (第三代热词方案 - 推荐)
   - 机制: 通过SeACo (Semantic-Augmented Contextual) 机制，采用语义增强的上下文热词方案
   - 特点: 
     * 较第一代contextual_paraformer有更高的热词召回率
     * 生效更稳定，训练更灵活
     * 支持热词权重设置，可以控制热词的生效强度
   - 适用场景: 热词相对固定，需要高准确率识别的专业领域（医疗、金融、法律等）
   - 模型: iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch

3. contextual_paraformer (第一代热词方案)
   - 机制: 通过CLAS (Contextual Listening and Spelling) 上下文编码动态融入热词信息
   - 特点: 
     * 推理时动态加载热词，灵活性高
     * 已被seaco_paraformer取代，效果和稳定性不如新一代
   - 适用场景: 热词需要动态调整，多场景切换的应用（兼容旧项目）
   - 模型: iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404
""")
        
        print("""
二、基于本次测评的推荐
=======================
""")
        
        best_accuracy = None
        best_speed = None
        best_memory = None
        
        for model_name, result in self.results.items():
            if not result.inference_times:
                continue
            
            exact_acc = result.exact_matches / result.total_hotwords if result.total_hotwords > 0 else 0.0
            avg_time = statistics.mean(result.inference_times)
            avg_cpu = statistics.mean(result.cpu_memory) if result.cpu_memory else float('inf')
            
            if best_accuracy is None or exact_acc > (best_accuracy[1] if best_accuracy else 0):
                best_accuracy = (model_name, exact_acc)
            
            if best_speed is None or avg_time < (best_speed[1] if best_speed else float('inf')):
                best_speed = (model_name, avg_time)
            
            if best_memory is None or avg_cpu < (best_memory[1] if best_memory else float('inf')):
                best_memory = (model_name, avg_cpu)
        
        if best_accuracy:
            print(f"✓ 准确率最高: {best_accuracy[0]} (精确匹配率: {best_accuracy[1]*100:.1f}%)")
        if best_speed:
            print(f"✓ 速度最快: {best_speed[0]} (平均推理时间: {best_speed[1]:.3f}秒)")
        if best_memory:
            print(f"✓ 内存最省: {best_memory[0]} (平均CPU内存: {best_memory[1]:.1f}MB)")
        
        print("""
三、场景选择建议
===============

【推荐优先级】
生产环境首选: seaco_paraformer (第三代，效果最好，最稳定)
基线测试用: paraformer (基础模型，速度快)
兼容旧项目: contextual_paraformer (第一代，已不推荐新项目使用)

场景1: 通用语音识别，热词不固定
  → 推荐: paraformer
  → 理由: 推理速度快，资源占用低，适合日常通用场景
  → 注意: 此模型不支持热词定制，完全依赖模型泛化能力

场景2: 专业领域（如医疗、金融、法律），热词固定
  → 推荐: seaco_paraformer ⭐ 首选
  → 理由: 
     * 第三代热词方案，热词召回率最高
     * 生效稳定，支持热词权重设置
     * 最适合专业术语识别场景

场景3: 多租户/多场景切换，热词需要动态调整
  → 推荐: seaco_paraformer ⭐ 首选
  → 理由: 同样支持运行时动态加载热词，且效果比contextual_paraformer更好
  → 备选: contextual_paraformer (仅用于兼容旧项目)

场景4: 资源受限的边缘设备
  → 推荐: paraformer
  → 理由: 内存占用最低，推理速度最快
  → 注意: 无热词定制能力

场景5: 实时流式识别
  → 推荐: 根据热词需求选择
  - 无热词需求: paraformer (速度最快)
  - 需要热词: 使用seaco_paraformer的流式版本

【热词使用技巧】
1. 热词数量: 建议不超过10个，过多会影响识别效果
2. 热词格式: 使用英文逗号分隔，不要加空格
3. 热词权重: seaco_paraformer支持设置权重，可以控制热词的生效强度
4. 生效时机: 热词配置在点击「开始识别」的瞬间生效，需确保按正确顺序操作
""")
        
        print("""
四、总结
======

三种模型的核心对比：

| 模型 | 热词支持 | 推荐程度 | 适用场景 |
|------|----------|----------|----------|
| paraformer | ❌ 无 | 基线测试 | 通用语音识别 |
| seaco_paraformer | ✅ 第三代 | ⭐ 生产首选 | 所有需要热词的场景 |
| contextual_paraformer | ✅ 第一代 | ⚠️ 兼容旧项目 | 仅用于维护现有系统 |

选择建议：
1. 新项目需要热词功能: 直接选择 seaco_paraformer
2. 通用场景无需热词: 使用 paraformer
3. 维护旧项目: 可以继续使用 contextual_paraformer，但建议逐步迁移到 seaco_paraformer

生产环境最佳实践：
- 使用 seaco_paraformer + VAD模型 + 标点模型 组合
- 热词列表保持精简（5-10个效果最佳）
- 根据业务场景定期更新热词列表
- 进行充分的AB测试，验证热词效果
""")
        
        print(f"\n{'#'*60}")
        print(f"测评完成")
        print(f"{'#'*60}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='FunASR 热词模型横向测评脚本')
    parser.add_argument('--audio', type=str, required=True, help='测试音频文件路径')
    parser.add_argument('--hotwords', type=str, nargs='+', default=["阿里云", "通义", "魔搭"],
                        help='目标热词列表 (默认: 阿里云 通义 魔搭)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                        help='推理设备 (默认: cpu)')
    parser.add_argument('--repeat', type=int, default=10,
                        help='重复推理次数 (默认: 10)')
    parser.add_argument('--models', type=str, nargs='+', 
                        default=['paraformer', 'seaco_paraformer', 'contextual_paraformer'],
                        choices=['paraformer', 'seaco_paraformer', 'contextual_paraformer'],
                        help='要测试的模型列表 (默认: 全部)')
    
    args = parser.parse_args()
    
    benchmark = HotwordBenchmark(
        audio_path=args.audio,
        hotwords=args.hotwords,
        device=args.device,
        repeat=args.repeat,
    )
    
    if args.models != ['paraformer', 'seaco_paraformer', 'contextual_paraformer']:
        benchmark.model_configs = {k: v for k, v in benchmark.model_configs.items() if k in args.models}
    
    benchmark.run_all()


if __name__ == "__main__":
    main()
