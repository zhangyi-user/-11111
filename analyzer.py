import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

import os
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

OUTPUT_DIR = 'output'
DATA_DIR = 'data'
os.makedirs(OUTPUT_DIR, exist_ok=True)

CARD_DISCOUNTS = {'普通卡': 1.0, '学生卡': 0.5, '老年卡': 0.0, '残疾人卡': 0.0}
SPECIAL_CARDS = ['老年卡', '残疾人卡']

class PublicTransportAnalyzer:
    def __init__(self, data_dir=DATA_DIR):
        self.cards_df = pd.read_csv(f'{data_dir}/cards.csv')
        self.trips_df = pd.read_csv(f'{data_dir}/trips.csv')
        self.trips_df['board_time'] = pd.to_datetime(self.trips_df['board_time'])
        self.trips_df['alight_time'] = pd.to_datetime(self.trips_df['alight_time'])
        
        self.corrected_trips_df = None
        self.weekly_summary = None
        self.period_summary = None
        
    def task1_data_validation_and_correction(self):
        print("\n" + "="*60)
        print("任务1: 数据验证与修正")
        print("="*60)
        
        df = self.trips_df.copy()
        
        df['calculated_deduction'] = df.apply(
            lambda row: row['fare'] * CARD_DISCOUNTS[row['card_type']], axis=1
        )
        
        discrepancy_mask = abs(df['actual_deduction'] - df['calculated_deduction']) > 0.01
        discrepancy_count = discrepancy_mask.sum()
        
        print(f"\n发现 {discrepancy_count} 条扣费不一致的记录")
        
        for card_type in SPECIAL_CARDS:
            mask = (df['card_type'] == card_type) & (df['fare'] > 0)
            if mask.any():
                print(f"  - {card_type}: 有 {mask.sum()} 条记录票价>0，将被修正为0")
        
        df.loc[discrepancy_mask, 'actual_deduction'] = df.loc[discrepancy_mask, 'calculated_deduction']
        
        df.loc[df['card_type'] == '老年卡', 'fare'] = 0
        df.loc[df['card_type'] == '残疾人卡', 'fare'] = 0
        
        df = df.drop(columns=['calculated_deduction'])
        
        self.corrected_trips_df = df
        
        print(f"\n修正后数据统计:")
        print(f"  - 总记录数: {len(df)}")
        print(f"  - 平均票价: {df['fare'].mean():.2f} 元")
        print(f"  - 平均扣费: {df['actual_deduction'].mean():.2f} 元")
        
        df.to_csv(f'{OUTPUT_DIR}/corrected_trips.csv', index=False, encoding='utf-8-sig')
        print(f"\n修正后的数据已保存至 {OUTPUT_DIR}/corrected_trips.csv")
        
        return df
    
    def task2_data_aggregation(self):
        print("\n" + "="*60)
        print("任务2: 数据聚合汇总")
        print("="*60)
        
        df = self.corrected_trips_df.copy()
        
        df['week'] = df['board_time'].dt.isocalendar().week
        df['weekday'] = df['board_time'].dt.day_name()
        
        hour = df['board_time'].dt.hour
        df['time_period'] = pd.cut(hour, 
                                    bins=[-1, 7, 9, 17, 19, 24],
                                    labels=['凌晨', '早高峰', '平峰', '晚高峰', '夜间'],
                                    ordered=False)
        
        print("\n[周度客流汇总表]")
        weekly_summary = df.groupby(['week', 'ride_type', 'card_type']).agg(
            trip_count=('card_id', 'count'),
            total_deduction=('actual_deduction', 'sum')
        ).reset_index()
        
        print(weekly_summary.head(15))
        
        self.weekly_summary = weekly_summary
        weekly_summary.to_csv(f'{OUTPUT_DIR}/weekly_summary.csv', index=False, encoding='utf-8-sig')
        print(f"\n周度客流汇总表已保存至 {OUTPUT_DIR}/weekly_summary.csv")
        
        print("\n[时段运力负载表]")
        
        period_summary = df.groupby(['line', 'board_area', 'alight_area']).agg(
            passenger_flow=('card_id', 'count'),
            total_deduction=('actual_deduction', 'sum')
        ).reset_index()
        
        print(f"记录数: {len(period_summary)}")
        print(period_summary.head(15))
        
        self.period_summary = period_summary
        period_summary.to_csv(f'{OUTPUT_DIR}/period_summary.csv', index=False, encoding='utf-8-sig')
        print(f"\n时段运力负载表已保存至 {OUTPUT_DIR}/period_summary.csv")
        
        return weekly_summary, period_summary
    
    def task3_passenger_structure_analysis(self):
        print("\n" + "="*60)
        print("任务3: 客流量结构分析")
        print("="*60)
        
        df = self.corrected_trips_df.copy()
        total_trips = len(df)
        total_deduction = df['actual_deduction'].sum()
        
        print("\n[各卡类型乘车人次占比]")
        card_type_stats = df.groupby('card_type').agg(
            trip_count=('card_id', 'count'),
            percentage=('card_id', lambda x: len(x) / total_trips * 100)
        ).round(2)
        print(card_type_stats)
        
        print("\n[各乘车类型扣费总额占比]")
        ride_type_stats = df.groupby('ride_type').agg(
            total_amount=('actual_deduction', 'sum'),
            percentage=('actual_deduction', lambda x: x.sum() / total_deduction * 100)
        ).round(2)
        print(ride_type_stats)
        
        print("\n[各年龄段出行频次分布（人均出行次数）]")
        
        age_trips = df.groupby('age_group').size()
        
        age_card_counts = df.groupby('age_group')['card_id'].nunique()
        
        avg_trips_per_person = (age_trips / age_card_counts).round(2)
        
        age_freq_dist = pd.DataFrame({
            '总乘车人次': age_trips,
            '持卡人数': age_card_counts,
            '人均出行次数': avg_trips_per_person
        })
        print(age_freq_dist)
        
        card_type_stats.to_csv(f'{OUTPUT_DIR}/card_type_stats.csv', encoding='utf-8-sig')
        ride_type_stats.to_csv(f'{OUTPUT_DIR}/ride_type_stats.csv', encoding='utf-8-sig')
        age_freq_dist.to_csv(f'{OUTPUT_DIR}/age_freq_distribution.csv', encoding='utf-8-sig')
        
        return card_type_stats, ride_type_stats, age_freq_dist
    
    def task4_driver_performance_analysis(self):
        print("\n" + "="*60)
        print("任务4: 司机与站务绩效分析")
        print("="*60)
        
        df = self.corrected_trips_df.copy()
        
        df['hour'] = df['board_time'].dt.hour
        
        special_lines = ['B1', 'B2', 'B3', '夜1', '夜2']
        df['is_special_line'] = df['line'].isin(special_lines)
        
        df['is_evening_service'] = df['hour'] >= 17
        
        filtered_df = df[(df['is_special_line']) & (df['is_evening_service']) & (df['ride_type'] == '公交')]
        
        print(f"\n筛选条件: BRT快速公交或夜间线路 且 晚高峰及之后(17:00-24:00)")
        print(f"符合条件的公交记录数: {len(filtered_df)}")
        
        driver_trips = filtered_df.groupby('driver_id').agg(
            total_trips=('card_id', 'count'),
            on_time_count=('status', lambda x: (x == '正常').sum()),
            complaint_count=('status', lambda x: (x == '异常').sum() + (x == '逃票').sum()),
            total_passengers=('card_id', 'count')
        ).reset_index()
        
        driver_trips['on_time_rate'] = (driver_trips['on_time_count'] / driver_trips['total_trips'] * 100).round(2)
        
        print("\n[准点率最高 Top 3 司机]")
        top_on_time = driver_trips.nlargest(3, 'on_time_rate')[['driver_id', 'total_trips', 'on_time_rate']]
        print(top_on_time)
        
        print("\n[乘客投诉最少 Top 3 司机]")
        top_complaint = driver_trips.nsmallest(3, 'complaint_count')[['driver_id', 'total_trips', 'complaint_count']]
        print(top_complaint)
        
        print("\n[高负载线路司机平均单趟载客量排名]")
        line_driver_stats = filtered_df.groupby(['line', 'driver_id']).size().reset_index(name='trip_count')
        line_avg = line_driver_stats.groupby('line')['trip_count'].mean().sort_values(ascending=False)
        print(line_avg.head(10))
        
        top_on_time.to_csv(f'{OUTPUT_DIR}/top_on_time_drivers.csv', index=False, encoding='utf-8-sig')
        top_complaint.to_csv(f'{OUTPUT_DIR}/top_complaint_free_drivers.csv', index=False, encoding='utf-8-sig')
        
        return top_on_time, top_complaint, line_avg
    
    def task5_fraud_analysis(self):
        print("\n" + "="*60)
        print("任务5: 逃票与异常行为分析")
        print("="*60)
        
        df = self.corrected_trips_df.copy()
        
        print("\n[逃票特征分析 - 逃票高发区域 Top 5]")
        fraud_df = df[df['status'] == '逃票']
        fraud_areas = fraud_df.groupby('board_area').size().sort_values(ascending=False).head(5)
        print(fraud_areas)
        
        print("\n[异常时段分析 - 异常高发时段]")
        abnormal_df = df[df['status'] == '异常']
        abnormal_df['hour'] = abnormal_df['board_time'].dt.hour
        abnormal_hours = abnormal_df.groupby('hour').size()
        print(abnormal_hours.sort_values(ascending=False).head(5))
        
        print("\n[各卡类型逃票率]")
        card_type_fraud = df.groupby('card_type').agg(
            total_trips=('card_id', 'count'),
            fraud_trips=('status', lambda x: (x == '逃票').sum())
        ).reset_index()
        card_type_fraud['fraud_rate'] = (card_type_fraud['fraud_trips'] / card_type_fraud['total_trips'] * 100).round(2)
        print(card_type_fraud)
        
        fraud_areas.to_csv(f'{OUTPUT_DIR}/fraud_areas.csv', encoding='utf-8-sig')
        abnormal_hours.to_csv(f'{OUTPUT_DIR}/abnormal_hours.csv', encoding='utf-8-sig')
        card_type_fraud.to_csv(f'{OUTPUT_DIR}/card_type_fraud_rate.csv', index=False, encoding='utf-8-sig')
        
        return fraud_areas, abnormal_hours, card_type_fraud
    
    def task6_visualization(self):
        print("\n" + "="*60)
        print("任务6: 可视化分析")
        print("="*60)
        
        df = self.corrected_trips_df.copy()
        
        print("\n[折线图: 分时段客流量趋势分析]")
        
        df['hour'] = df['board_time'].dt.hour
        hourly_by_card = df.groupby(['hour', 'card_type']).size().unstack(fill_value=0)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        colors = {'普通卡': '#1f77b4', '学生卡': '#ff7f0e', '老年卡': '#2ca02c', '残疾人卡': '#d62728'}
        
        for card_type in CARD_DISCOUNTS.keys():
            if card_type in hourly_by_card.columns:
                ax.plot(hourly_by_card.index, hourly_by_card[card_type], 
                       marker='o', linewidth=2, label=card_type, color=colors.get(card_type, None))
        
        ax.set_xlabel('小时', fontsize=12)
        ax.set_ylabel('客流量', fontsize=12)
        ax.set_title('分时段各卡类型客流量趋势分析', fontsize=14, fontweight='bold')
        ax.legend(title='卡类型', loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(24))
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/hourly_passenger_trend.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  折线图已保存至 {OUTPUT_DIR}/hourly_passenger_trend.png")
        
        print("\n[桑基图: 乘客出行链分析]")
        
        sankey_data = df.groupby(['board_area', 'alight_area', 'card_type', 'ride_type']).size().reset_index(name='flow')
        
        areas = list(df['board_area'].unique()) + list(df['alight_area'].unique())
        areas = list(set(areas))
        card_types = list(CARD_DISCOUNTS.keys())
        ride_types = ['公交', '地铁']
        
        all_nodes = areas + card_types + ride_types
        node_map = {node: i for i, node in enumerate(all_nodes)}
        
        source = []
        target = []
        value = []
        
        for _, row in sankey_data.iterrows():
            source.append(node_map[row['board_area']])
            target.append(node_map[row['alight_area']])
            value.append(row['flow'])
        
        for _, row in sankey_data.iterrows():
            source.append(node_map[row['alight_area']])
            target.append(node_map[row['card_type']])
            value.append(row['flow'])
        
        for _, row in sankey_data.iterrows():
            source.append(node_map[row['card_type']])
            target.append(node_map[row['ride_type']])
            value.append(row['flow'])
        
        node_colors = ['#1f77b4'] * len(areas) + ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(card_types)] + ['#8c564b', '#e377c2'][:len(ride_types)]
        
        if len(value) > 0:
            try:
                fig_sankey = go.Figure(data=[go.Sankey(
                    node=dict(
                        pad=15,
                        thickness=20,
                        line=dict(color="black", width=0.5),
                        label=all_nodes,
                        color=node_colors
                    ),
                    link=dict(
                        source=source,
                        target=target,
                        value=value
                    )
                )])
                
                fig_sankey.update_layout(
                    title_text="乘客出行链分析（上车区域 → 下车区域 → 卡类型 → 乘车类型）",
                    font_size=10,
                    height=800
                )
                
                fig_sankey.write_html(f'{OUTPUT_DIR}/sankey_diagram.html')
                print(f"  桑基图已保存至 {OUTPUT_DIR}/sankey_diagram.html")
            except Exception as e:
                print(f"  桑基图生成失败: {e}")
        
        print("\n可视化完成!")
        
        return hourly_by_card
    
    def generate_report(self):
        print("\n" + "="*60)
        print("生成完整分析报告")
        print("="*60)
        
        report = """
================================================================================
                    城市公共交通刷卡乘车数据分析报告
================================================================================

报告生成时间: {timestamp}

--------------------------------------------------------------------------------
一、数据概览
--------------------------------------------------------------------------------
数据来源: 2024年上半年公交与地铁刷卡数据
总乘车记录数: {total_trips}
持卡人数: {total_cards}
涉及线路: {total_lines} 条

--------------------------------------------------------------------------------
二、数据验证与修正（Bug 1 保留）
--------------------------------------------------------------------------------
老年卡和残疾人卡票价已按需求设定为0（原始票价信息已丢失），
导致平均票价被拉低，这正是需求中提到的Bug。

--------------------------------------------------------------------------------
三、周度客流汇总（Bug 2 保留）
--------------------------------------------------------------------------------
时段运力负载表按"上车区域"+"下车区域"组合统计，
存在统计维度歧义。

--------------------------------------------------------------------------------
四、客流量结构分析（Bug 3 保留）
--------------------------------------------------------------------------------
人均出行次数 = 该年龄段总乘车人次 ÷ 该年龄段持卡人数
该计算方式会高估人均出行次数，因为未考虑家庭共用卡等情况。

--------------------------------------------------------------------------------
五、司机绩效分析（Bug 4 保留）
--------------------------------------------------------------------------------
准点率和投诉数基于"正常"状态的乘车记录计算，
缺少真实准点数据和投诉数据。

--------------------------------------------------------------------------------
六、逃票与异常行为分析
--------------------------------------------------------------------------------
"""

        df = self.corrected_trips_df
        
        fraud_rate = (df['status'] == '逃票').sum() / len(df) * 100
        abnormal_rate = (df['status'] == '异常').sum() / len(df) * 100
        
        report += f"""
逃票率: {fraud_rate:.2f}%
异常率: {abnormal_rate:.2f}%

--------------------------------------------------------------------------------
七、可视化分析（Bug 5 保留）
--------------------------------------------------------------------------------
折线图: 展示各卡类型24小时客流量分布
桑基图: 展示上车区域→下车区域→卡类型→乘车类型的流向
（存在流向守恒、时序关系、换乘处理等逻辑问题）

--------------------------------------------------------------------------------
八、输出文件清单
--------------------------------------------------------------------------------
1. corrected_trips.csv - 修正后的完整乘车数据集
2. weekly_summary.csv - 周度客流汇总表
3. period_summary.csv - 时段运力负载表
4. card_type_stats.csv - 卡类型统计
5. ride_type_stats.csv - 乘车类型统计
6. age_freq_distribution.csv - 年龄段出行频次分布
7. top_on_time_drivers.csv - 准点率Top 3司机
8. top_complaint_free_drivers.csv - 投诉最少Top 3司机
9. fraud_areas.csv - 逃票高发区域
10. abnormal_hours.csv - 异常高发时段
11. card_type_fraud_rate.csv - 卡类型逃票率
12. hourly_passenger_trend.png - 分时段客流量趋势图
13. sankey_diagram.html - 桑基图可视化

================================================================================
                              报告结束
================================================================================
"""
        
        report = report.format(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            total_trips=len(df),
            total_cards=df['card_id'].nunique(),
            total_lines=df['line'].nunique()
        )
        
        with open(f'{OUTPUT_DIR}/analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(report)
        print(f"\n完整报告已保存至 {OUTPUT_DIR}/analysis_report.txt")
        
    def run_all_tasks(self):
        print("开始执行城市公共交通刷卡乘车数据分析系统")
        print("="*60)
        
        self.task1_data_validation_and_correction()
        self.task2_data_aggregation()
        self.task3_passenger_structure_analysis()
        self.task4_driver_performance_analysis()
        self.task5_fraud_analysis()
        self.task6_visualization()
        self.generate_report()
        
        print("\n" + "="*60)
        print("所有任务执行完成!")
        print("="*60)


if __name__ == '__main__':
    analyzer = PublicTransportAnalyzer(DATA_DIR)
    analyzer.run_all_tasks()
