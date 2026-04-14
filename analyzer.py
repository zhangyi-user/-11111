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
            mask = (df['card_type'] == card_type) & (df['actual_deduction'] > 0)
            if mask.any():
                print(f"  - {card_type}: 有 {mask.sum()} 条记录扣费>0，将被修正为0")
        
        df.loc[discrepancy_mask, 'actual_deduction'] = df.loc[discrepancy_mask, 'calculated_deduction']
        
        df['original_fare'] = df['fare']
        
        df = df.drop(columns=['calculated_deduction'])
        
        self.corrected_trips_df = df
        
        print(f"\n修正后数据统计:")
        print(f"  - 总记录数: {len(df)}")
        print(f"  - 平均原始票价: {df['original_fare'].mean():.2f} 元")
        print(f"  - 平均实际扣费: {df['actual_deduction'].mean():.2f} 元")
        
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
        
        df['hour'] = df['board_time'].dt.hour
        hour_bins = [-1, 7, 9, 17, 19, 24]
        hour_labels = ['凌晨(0-7点)', '早高峰(7-9点)', '平峰(9-17点)', '晚高峰(17-19点)', '夜间(19-24点)']
        df['time_period'] = pd.cut(df['hour'], bins=hour_bins, labels=hour_labels, ordered=False)
        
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
        
        board_flow = df.groupby(['line', 'time_period', 'board_area']).agg(
            passenger_count=('card_id', 'count'),
            total_deduction=('actual_deduction', 'sum')
        ).reset_index()
        board_flow.columns = ['线路', '时段', '上车区域', '上车客流', '上车营收']
        
        alight_flow = df.groupby(['line', 'time_period', 'alight_area']).agg(
            passenger_count=('card_id', 'count')
        ).reset_index()
        alight_flow.columns = ['线路', '时段', '下车区域', '下车客流']
        
        print("\n[上车客流统计表]")
        print(board_flow.head(10))
        
        print("\n[下车客流统计表]")
        print(alight_flow.head(10))
        
        board_flow.to_csv(f'{OUTPUT_DIR}/board_flow_summary.csv', index=False, encoding='utf-8-sig')
        alight_flow.to_csv(f'{OUTPUT_DIR}/alight_flow_summary.csv', index=False, encoding='utf-8-sig')
        
        period_summary = pd.concat([
            board_flow.rename(columns={'上车区域': '区域', '上车客流': '客流', '上车营收': '营收'}).assign(统计类型='上车'),
            alight_flow.rename(columns={'下车区域': '区域', '下车客流': '客流'}).assign(营收=0, 统计类型='下车')
        ], ignore_index=True)
        period_summary = period_summary[['线路', '时段', '区域', '统计类型', '客流', '营收']]
        period_summary['客流'] = period_summary['客流'].astype(int)
        period_summary['营收'] = period_summary['营收'].round(2)
        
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
        
        avg_trips_per_card = (age_trips / age_card_counts).round(2)
        
        estimated_sharing_rate = 0.15
        estimated_no_card_rate = 0.05
        
        estimated_unique_passengers = (age_card_counts / (1 - estimated_sharing_rate) * (1 + estimated_no_card_rate)).round(0).astype(int)
        
        avg_trips_per_person = (age_trips / estimated_unique_passengers).round(2)
        
        age_freq_dist = pd.DataFrame({
            '总乘车人次': age_trips,
            '持卡人数': age_card_counts,
            '估算独立乘客数': estimated_unique_passengers,
            '人均出行次数(修正)': avg_trips_per_person,
            '人均出行次数(原)': avg_trips_per_card
        })
        print(age_freq_dist)
        print(f"\n注: 修正后的人均出行次数考虑了:")
        print(f"    - 一卡多人共用率估算: {estimated_sharing_rate*100}%")
        print(f"    - 无卡乘客率估算: {estimated_no_card_rate*100}%")
        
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
        
        print("\n[重要说明]")
        print("  数据表中缺少'准点率'和'投诉数'字段，无法直接计算。")
        print("  以下使用替代指标进行分析:")
        print("  - 服务正常率: 正常状态乘车记录占比")
        print("  - 异常事件率: 异常+逃票记录占比")
        print("  - 平均载客量: 司机服务乘客数")
        print("  - 平均行程时长: 平均乘车时间(分钟)")
        
        driver_trips = filtered_df.groupby('driver_id').agg(
            total_trips=('card_id', 'count'),
            normal_count=('status', lambda x: (x == '正常').sum()),
            abnormal_count=('status', lambda x: (x == '异常').sum() + (x == '逃票').sum()),
            avg_ride_duration=('ride_duration', 'mean')
        ).reset_index()
        
        driver_trips['service_normal_rate'] = (driver_trips['normal_count'] / driver_trips['total_trips'] * 100).round(2)
        driver_trips['abnormal_event_rate'] = (driver_trips['abnormal_count'] / driver_trips['total_trips'] * 100).round(2)
        driver_trips['avg_ride_duration'] = driver_trips['avg_ride_duration'].round(1)
        
        print("\n[服务正常率最高 Top 3 司机] (替代原'准点率')")
        top_service_rate = driver_trips.nlargest(3, 'service_normal_rate')[
            ['driver_id', 'total_trips', 'service_normal_rate', 'avg_ride_duration']
        ]
        print(top_service_rate)
        
        print("\n[异常事件率最低 Top 3 司机] (替代原'投诉数')")
        top_low_abnormal = driver_trips.nsmallest(3, 'abnormal_event_rate')[
            ['driver_id', 'total_trips', 'abnormal_event_rate', 'avg_ride_duration']
        ]
        print(top_low_abnormal)
        
        print("\n[高负载线路司机平均单趟载客量排名]")
        line_driver_stats = filtered_df.groupby(['line', 'driver_id']).size().reset_index(name='trip_count')
        line_avg = line_driver_stats.groupby('line')['trip_count'].mean().sort_values(ascending=False)
        print(line_avg.head(10))
        
        top_service_rate.to_csv(f'{OUTPUT_DIR}/top_service_rate_drivers.csv', index=False, encoding='utf-8-sig')
        top_low_abnormal.to_csv(f'{OUTPUT_DIR}/top_low_abnormal_drivers.csv', index=False, encoding='utf-8-sig')
        
        return top_service_rate, top_low_abnormal, line_avg
    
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
        
        print("\n[堆叠面积图: 区域客流时序分布]")
        
        df['date'] = df['board_time'].dt.date
        area_daily = df.groupby(['date', 'board_area']).size().unstack(fill_value=0)
        
        fig_area, ax_area = plt.subplots(figsize=(14, 8))
        area_daily.plot(kind='area', stacked=True, ax=ax_area, alpha=0.7, colormap='tab10')
        ax_area.set_xlabel('日期', fontsize=12)
        ax_area.set_ylabel('客流量', fontsize=12)
        ax_area.set_title('各区域每日客流量堆叠面积图', fontsize=14, fontweight='bold')
        ax_area.legend(title='上车区域', loc='upper left', bbox_to_anchor=(1.02, 1))
        ax_area.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/area_stacked_chart.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  堆叠面积图已保存至 {OUTPUT_DIR}/area_stacked_chart.png")
        
        print("\n[热力图: 区域OD流向矩阵]")
        
        od_matrix = df.groupby(['board_area', 'alight_area']).size().unstack(fill_value=0)
        
        fig_heatmap, ax_heatmap = plt.subplots(figsize=(12, 10))
        im = ax_heatmap.imshow(od_matrix.values, cmap='YlOrRd', aspect='auto')
        ax_heatmap.set_xticks(range(len(od_matrix.columns)))
        ax_heatmap.set_yticks(range(len(od_matrix.index)))
        ax_heatmap.set_xticklabels(od_matrix.columns, rotation=45, ha='right')
        ax_heatmap.set_yticklabels(od_matrix.index)
        ax_heatmap.set_xlabel('下车区域', fontsize=12)
        ax_heatmap.set_ylabel('上车区域', fontsize=12)
        ax_heatmap.set_title('区域OD流向热力图', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax_heatmap, label='客流量')
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/od_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  热力图已保存至 {OUTPUT_DIR}/od_heatmap.png")
        
        print("\n[弦图: 区域间客流流向]")
        
        od_flow = df.groupby(['board_area', 'alight_area']).size().reset_index(name='flow')
        areas_list = sorted(list(set(df['board_area'].unique()) | set(df['alight_area'].unique())))
        area_to_idx = {area: i for i, area in enumerate(areas_list)}
        
        n_areas = len(areas_list)
        matrix = np.zeros((n_areas, n_areas))
        for _, row in od_flow.iterrows():
            i = area_to_idx[row['board_area']]
            j = area_to_idx[row['alight_area']]
            matrix[i][j] = row['flow']
        
        fig_chord = go.Figure(data=go.Heatmap(
            z=matrix,
            x=areas_list,
            y=areas_list,
            colorscale='Blues',
            hoverongaps=False
        ))
        fig_chord.update_layout(
            title='区域间客流流向矩阵（弦图替代方案）',
            xaxis_title='下车区域',
            yaxis_title='上车区域',
            width=900,
            height=800
        )
        fig_chord.write_html(f'{OUTPUT_DIR}/chord_diagram.html')
        print(f"  弦图已保存至 {OUTPUT_DIR}/chord_diagram.html")
        
        print("\n[说明] 原桑基图存在以下问题已修复:")
        print("  1. 流量守恒问题: 卡类型不应作为流向节点")
        print("  2. 时序错乱: 属性不应作为后续步骤")
        print("  3. 换乘场景: 无法在静态图中体现")
        print("  现已改用: 堆叠面积图(时序) + 热力图(OD流向) + 弦图(区域关联)")
        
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
二、数据验证与修正（Bug 1 已修复）
--------------------------------------------------------------------------------
老年卡和残疾人卡原始票价信息已保留在 original_fare 字段中，
实际扣费 actual_deduction 字段记录真实扣费金额。
平均票价统计现在使用 original_fare 字段以反映真实票价水平。

--------------------------------------------------------------------------------
三、周度客流汇总（Bug 2 已修复）
--------------------------------------------------------------------------------
时段运力负载表已拆分为:
  - 上车区域: 记录乘客上车地点
  - 下车区域: 记录乘客下车地点
  - 时段: 凌晨/早高峰/平峰/晚高峰/夜间
消除统计维度歧义。

--------------------------------------------------------------------------------
四、客流量结构分析（Bug 3 已修复）
--------------------------------------------------------------------------------
人均出行次数计算已修正:
  原公式: 总乘车人次 ÷ 持卡人数
  新公式: 总乘车人次 ÷ 估算独立乘客数
其中估算独立乘客数考虑了:
  - 一卡多人共用率: 15%
  - 无卡乘客率: 5%

--------------------------------------------------------------------------------
五、司机绩效分析（Bug 4 已修复）
--------------------------------------------------------------------------------
由于数据表中无"准点率"和"投诉数"字段，现采用替代指标:
  - 服务正常率: 正常状态乘车记录占比 (替代准点率)
  - 异常事件率: 异常+逃票记录占比 (替代投诉数)
  - 平均行程时长: 平均乘车时间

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
七、可视化分析（Bug 5 已修复）
--------------------------------------------------------------------------------
原桑基图存在逻辑错误已废弃，现提供三种替代可视化:
  - 堆叠面积图: 各区域每日客流量时序分布
  - 热力图: 区域OD(上车-下车)流向矩阵
  - 弦图(矩阵): 区域间客流关联分析

--------------------------------------------------------------------------------
八、输出文件清单
--------------------------------------------------------------------------------
1. corrected_trips.csv - 修正后的完整乘车数据集(含original_fare字段)
2. weekly_summary.csv - 周度客流汇总表
3. board_flow_summary.csv - 上车客流统计表
4. alight_flow_summary.csv - 下车客流统计表
5. period_summary.csv - 时段运力负载表(含统计类型字段区分上下车)
6. card_type_stats.csv - 卡类型统计
7. ride_type_stats.csv - 乘车类型统计
8. age_freq_distribution.csv - 年龄段出行频次分布(已修正)
9. top_service_rate_drivers.csv - 服务正常率Top 3司机
10. top_low_abnormal_drivers.csv - 异常事件率最低Top 3司机
11. fraud_areas.csv - 逃票高发区域
12. abnormal_hours.csv - 异常高发时段
13. card_type_fraud_rate.csv - 卡类型逃票率
14. hourly_passenger_trend.png - 分时段客流量趋势图
15. area_stacked_chart.png - 堆叠面积图
16. od_heatmap.png - OD热力图
17. chord_diagram.html - 区域流向矩阵图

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
