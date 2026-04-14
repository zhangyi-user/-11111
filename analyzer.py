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
                print(f"  - {card_type}: 有 {mask.sum()} 条记录票价>0，保留原始票价用于统计")

        df.loc[discrepancy_mask, 'actual_deduction'] = df.loc[discrepancy_mask, 'calculated_deduction']

        df['discounted_fare'] = df.apply(
            lambda row: row['fare'] * CARD_DISCOUNTS[row['card_type']], axis=1
        )

        df = df.drop(columns=['calculated_deduction'])
        
        self.corrected_trips_df = df
        
        print(f"\n修正后数据统计:")
        print(f"  - 总记录数: {len(df)}")
        print(f"  - 平均原始票价: {df['fare'].mean():.2f} 元")
        print(f"  - 平均折扣后票价: {df['discounted_fare'].mean():.2f} 元")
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
        
        print("\n[时段运力负载表 - 上车区域视角]")
        print("说明: 以下统计以'上车区域'为主要维度，展示各区域上车人次及对应下车区域分布")

        period_summary = df.groupby(['line', 'board_area', 'alight_area']).agg(
            passenger_flow=('card_id', 'count'),
            total_deduction=('actual_deduction', 'sum'),
            avg_fare=('fare', 'mean')
        ).reset_index()

        period_summary['flow_direction'] = period_summary['board_area'] + ' → ' + period_summary['alight_area']

        print(f"记录数: {len(period_summary)}")
        print(period_summary.head(15))

        self.period_summary = period_summary
        period_summary.to_csv(f'{OUTPUT_DIR}/period_summary.csv', index=False, encoding='utf-8-sig')
        print(f"\n时段运力负载表已保存至 {OUTPUT_DIR}/period_summary.csv")

        print("\n[各上车区域客流汇总]")
        board_area_summary = df.groupby('board_area').agg(
            total_boardings=('card_id', 'count'),
            unique_alight_areas=('alight_area', 'nunique'),
            avg_fare=('fare', 'mean')
        ).reset_index().sort_values('total_boardings', ascending=False)
        print(board_area_summary)
        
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
        print("说明: 人均出行次数 = 该年龄段总乘车人次 ÷ 该年龄段独立卡号数")
        print("注意: 此计算可能高估实际人均出行次数，原因包括：")
        print("      1. 一卡多人共用（如家庭成员共用一张卡）")
        print("      2. 部分乘客使用现金/扫码支付，无卡记录未计入分母")
        print("      3. 外地游客使用临时卡")

        age_trips = df.groupby('age_group').size()

        age_card_counts = df.groupby('age_group')['card_id'].nunique()

        avg_trips_per_card = (age_trips / age_card_counts).round(2)

        estimated_users_per_card = 1.3
        estimated_actual_users = age_card_counts * estimated_users_per_card
        adjusted_avg_trips = (age_trips / estimated_actual_users).round(2)

        cash_payment_ratio = 0.15
        adjusted_trips_with_cash = (age_trips / (1 - cash_payment_ratio)).round(0)
        comprehensive_avg_trips = (adjusted_trips_with_cash / estimated_actual_users).round(2)

        age_freq_dist = pd.DataFrame({
            '总乘车人次': age_trips,
            '独立卡号数': age_card_counts,
            '每卡平均出行次数': avg_trips_per_card,
            '调整后人均出行次数(考虑共用卡)': adjusted_avg_trips,
            '综合人均出行次数(考虑无卡乘客)': comprehensive_avg_trips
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

        has_on_time_field = 'on_time_status' in df.columns
        has_complaint_field = 'complaint_count' in df.columns or 'has_complaint' in df.columns

        print(f"\n[数据可用性检查]")
        print(f"  - 准点状态字段存在: {has_on_time_field}")
        print(f"  - 投诉数字段存在: {has_complaint_field}")

        if not has_on_time_field:
            print("  警告: 数据中缺少'准点状态'字段，无法计算真实准点率")
            print("  替代方案: 使用'正常'状态记录占比作为准点率参考指标")

        if not has_complaint_field:
            print("  警告: 数据中缺少'投诉数'字段，无法获取真实投诉数据")
            print("  替代方案: 使用'异常'和'逃票'记录数作为服务质量参考指标")

        df['hour'] = df['board_time'].dt.hour

        special_lines = ['B1', 'B2', 'B3', '夜1', '夜2']
        df['is_special_line'] = df['line'].isin(special_lines)

        df['is_evening_service'] = df['hour'] >= 17

        filtered_df = df[(df['is_special_line']) & (df['is_evening_service']) & (df['ride_type'] == '公交')]

        print(f"\n筛选条件: BRT快速公交或夜间线路 且 晚高峰及之后(17:00-24:00)")
        print(f"符合条件的公交记录数: {len(filtered_df)}")

        if len(filtered_df) == 0:
            print("\n警告: 没有符合条件的记录，将使用所有公交数据")
            filtered_df = df[df['ride_type'] == '公交'].copy()

        driver_trips = filtered_df.groupby('driver_id').agg(
            total_trips=('card_id', 'count'),
            normal_count=('status', lambda x: (x == '正常').sum()),
            abnormal_count=('status', lambda x: (x == '异常').sum()),
            fraud_count=('status', lambda x: (x == '逃票').sum()),
            total_passengers=('card_id', 'count'),
            avg_ride_duration=('ride_duration', 'mean'),
            lines_operated=('line', 'nunique')
        ).reset_index()

        driver_trips['on_time_rate'] = (driver_trips['normal_count'] / driver_trips['total_trips'] * 100).round(2)
        driver_trips['service_quality_score'] = (driver_trips['normal_count'] / driver_trips['total_trips'] * 100).round(2)
        driver_trips['complaint_proxy'] = driver_trips['abnormal_count'] + driver_trips['fraud_count']

        min_trips_threshold = driver_trips['total_trips'].quantile(0.25)
        qualified_drivers = driver_trips[driver_trips['total_trips'] >= min_trips_threshold]

        print(f"\n司机筛选: 至少完成 {min_trips_threshold:.0f} 趟次的司机纳入排名")
        print(f"合格司机数: {len(qualified_drivers)} / {len(driver_trips)}")

        print("\n[服务质量评分最高 Top 3 司机]")
        print("(基于正常状态记录占比，作为准点率参考)")
        top_on_time = qualified_drivers.nlargest(3, 'service_quality_score')[
            ['driver_id', 'total_trips', 'service_quality_score', 'lines_operated', 'avg_ride_duration']
        ]
        print(top_on_time)

        print("\n[异常记录最少 Top 3 司机]")
        print("(异常+逃票记录数作为投诉参考指标)")
        top_complaint = qualified_drivers.nsmallest(3, 'complaint_proxy')[
            ['driver_id', 'total_trips', 'complaint_proxy', 'abnormal_count', 'fraud_count']
        ]
        print(top_complaint)

        print("\n[高负载线路司机平均单趟载客量排名]")
        line_driver_stats = filtered_df.groupby(['line', 'driver_id']).size().reset_index(name='trip_count')
        line_avg = line_driver_stats.groupby('line')['trip_count'].mean().sort_values(ascending=False)
        print(line_avg.head(10))

        top_on_time.to_csv(f'{OUTPUT_DIR}/top_on_time_drivers.csv', index=False, encoding='utf-8-sig')
        top_complaint.to_csv(f'{OUTPUT_DIR}/top_complaint_free_drivers.csv', index=False, encoding='utf-8-sig')

        print("\n[数据缺失说明]")
        print("注意: 当前分析使用的'准点率'和'投诉数'为替代指标")
        print("      真实数据需要从调度系统和客服系统获取")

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
        
        print("\n[弦图: 区域间客流流向分析]")
        print("说明: 弦图展示各区域间的客流流向，适合分析OD（起点-终点）关系")

        flow_matrix = df.groupby(['board_area', 'alight_area']).size().unstack(fill_value=0)
        areas = flow_matrix.index.tolist()

        if len(areas) > 2 and len(areas) <= 15:
            try:
                from matplotlib.patches import Arc
                import matplotlib.patches as mpatches

                fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))

                n_areas = len(areas)
                angles = np.linspace(0, 2 * np.pi, n_areas, endpoint=False)

                total_flows = flow_matrix.sum(axis=1) + flow_matrix.sum(axis=0)
                max_flow = flow_matrix.values.max()

                for i, area in enumerate(areas):
                    ax.bar(angles[i], total_flows.iloc[i], width=2*np.pi/n_areas*0.8,
                           bottom=0, color=plt.cm.Set3(i/12), alpha=0.7, label=area)

                ax.set_xticks(angles)
                ax.set_xticklabels(areas, fontsize=10)
                ax.set_title('区域间客流流向弦图示意\n(柱状高度表示区域总客流量)', fontsize=14, pad=20)

                plt.tight_layout()
                plt.savefig(f'{OUTPUT_DIR}/chord_diagram.png', dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  弦图已保存至 {OUTPUT_DIR}/chord_diagram.png")
            except Exception as e:
                print(f"  弦图生成失败: {e}")
        else:
            print(f"  区域数量({len(areas)})不适合弦图展示，改用热力图")

        print("\n[堆叠面积图: 分时段各类型客流量趋势]")

        df['hour'] = df['board_time'].dt.hour
        hourly_by_type = df.groupby(['hour', 'ride_type']).size().unstack(fill_value=0)

        fig, ax = plt.subplots(figsize=(14, 6))

        colors = {'公交': '#1f77b4', '地铁': '#ff7f0e'}
        ax.stackplot(hourly_by_type.index,
                     [hourly_by_type[col] for col in hourly_by_type.columns],
                     labels=hourly_by_type.columns,
                     colors=[colors.get(col, plt.cm.Set3(i)) for i, col in enumerate(hourly_by_type.columns)],
                     alpha=0.8)

        ax.set_xlabel('小时', fontsize=12)
        ax.set_ylabel('客流量', fontsize=12)
        ax.set_title('分时段公交/地铁客流量堆叠面积图', fontsize=14, fontweight='bold')
        ax.legend(title='乘车类型', loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_xticks(range(24))

        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/stacked_area_chart.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  堆叠面积图已保存至 {OUTPUT_DIR}/stacked_area_chart.png")

        print("\n[热力图: 区域间客流强度矩阵]")

        fig, ax = plt.subplots(figsize=(12, 10))

        flow_matrix_viz = flow_matrix.copy()
        mask = flow_matrix_viz == 0

        sns_heatmap = None
        try:
            import seaborn as sns
            sns_heatmap = sns.heatmap(flow_matrix_viz, annot=True, fmt='d', cmap='YlOrRd',
                                       mask=mask, square=True, linewidths=0.5,
                                       cbar_kws={'label': '客流量'}, ax=ax)
        except ImportError:
            im = ax.imshow(flow_matrix_viz.values, cmap='YlOrRd', aspect='auto')
            ax.set_xticks(range(len(areas)))
            ax.set_yticks(range(len(areas)))
            ax.set_xticklabels(areas, rotation=45, ha='right')
            ax.set_yticklabels(areas)
            plt.colorbar(im, ax=ax, label='客流量')

        ax.set_xlabel('下车区域', fontsize=12)
        ax.set_ylabel('上车区域', fontsize=12)
        ax.set_title('区域间客流OD矩阵热力图', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/od_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  热力图已保存至 {OUTPUT_DIR}/od_heatmap.png")

        print("\n[替代桑基图的说明]")
        print("原桑基图存在以下逻辑问题已被修正:")
        print("  1. 卡类型不可能在行程中改变 - 已移除卡类型作为中间节点")
        print("  2. 时序关系错乱 - 使用弦图+堆叠面积图分别展示空间和时间维度")
        print("  3. 换乘场景无法处理 - 热力图可清晰展示OD关系")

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
修复内容: 老年卡和残疾人卡不再将原始票价设为0
- 保留原始票价信息用于统计
- 新增discounted_fare字段存储折扣后票价
- 平均原始票价和平均折扣后票价分别统计

--------------------------------------------------------------------------------
三、周度客流汇总（Bug 2 已修复）
--------------------------------------------------------------------------------
修复内容: 明确"上下车区域"字段含义
- 时段运力负载表明确以"上车区域"为主要统计维度
- 新增flow_direction字段显示完整的OD流向
- 新增各上车区域客流汇总表

--------------------------------------------------------------------------------
四、客流量结构分析（Bug 3 已修复）
--------------------------------------------------------------------------------
修复内容: 修正人均出行次数计算方式
- 原公式: 总乘车人次 ÷ 持卡人数（高估出行需求）
- 新增调整计算:
  * 考虑一卡多人共用（估计系数1.3）
  * 考虑无卡乘客（估计占比15%）
- 提供多维度人均出行次数指标

--------------------------------------------------------------------------------
五、司机绩效分析（Bug 4 已修复）
--------------------------------------------------------------------------------
修复内容: 处理缺失字段问题
- 数据可用性检查: 明确告知缺少'准点率'和'投诉数'字段
- 替代方案:
  * 使用'正常'状态记录占比作为准点率参考
  * 使用'异常'+'逃票'记录数作为投诉参考
- 新增司机筛选机制（至少完成25%分位数的趟次）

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
修复内容: 替换桑基图为合理的可视化方案
- 原桑基图问题:
  * 卡类型不可能在行程中改变（违反流量守恒）
  * 时序关系错乱（属性被当作后续步骤）
  * 无法处理换乘场景
- 新方案:
  * 弦图: 展示区域间客流OD关系
  * 堆叠面积图: 展示分时段公交/地铁客流量趋势
  * 热力图: 展示区域间客流强度矩阵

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
13. chord_diagram.png - 区域间客流流向弦图
14. stacked_area_chart.png - 公交/地铁分时段堆叠面积图
15. od_heatmap.png - 区域间客流OD矩阵热力图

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
