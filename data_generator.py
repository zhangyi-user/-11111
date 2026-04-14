import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

CARD_TYPES = ['普通卡', '学生卡', '老年卡', '残疾人卡']
CARD_DISCOUNTS = {'普通卡': 1.0, '学生卡': 0.5, '老年卡': 0.0, '残疾人卡': 0.0}
AGE_GROUPS = ['0-18', '19-35', '36-50', '51-65', '65+']
RIDE_TYPES = ['公交', '地铁']
PAYMENT_METHODS = ['刷卡', '扫码', 'NFC']
RIDE_STATUSES = ['正常', '逃票', '异常']

BUS_LINES = ['B1', 'B2', 'B3', '夜1', '夜2', '101', '102', '103', '201', '202']
SUBWAY_LINES = ['1号线', '2号线', '3号线', '4号线', '5号线']

AREAS = ['市中心', '东区', '西区', '南区', '北区', '开发区', '大学城', '工业园', '老城区', '新城区']

DRIVER_IDS = [f'D{str(i).zfill(4)}' for i in range(1, 101)]
STATION_IDS = [f'S{str(i).zfill(4)}' for i in range(1, 51)]

def generate_card_ids(n):
    return [f'C{str(i).zfill(8)}' for i in range(1, n+1)]

def generate_names(n):
    surnames = ['张', '王', '李', '刘', '陈', '杨', '黄', '赵', '周', '吴', '徐', '孙', '马', '朱', '胡', '郭', '何', '高', '林', '罗']
    given = ['伟', '芳', '娜', '敏', '静', '丽', '强', '磊', '军', '洋', '勇', '艳', '杰', '娟', '涛', '明', '超', '秀英', '华', '鑫']
    return [random.choice(surnames) + random.choice(given) + random.choice(given) for _ in range(n)]

def generate_trip_data(n_records=50000):
    n_cards = n_records // 2
    card_ids = generate_card_ids(n_cards)
    names = generate_names(n_cards)
    
    cards = []
    for i in range(n_cards):
        card_type = random.choices(CARD_TYPES, weights=[60, 20, 15, 5])[0]
        age_group = random.choice(AGE_GROUPS)
        cards.append({
            'card_id': card_ids[i],
            'name': names[i],
            'card_type': card_type,
            'age_group': age_group
        })
    
    cards_df = pd.DataFrame(cards)
    
    start_date = datetime(2024, 1, 1)
    records = []
    
    for _ in range(n_records):
        card = random.choice(cards)
        ride_type = random.choices(RIDE_TYPES, weights=[70, 30])[0]
        
        if ride_type == '公交':
            line = random.choice(BUS_LINES)
            driver_id = random.choice(DRIVER_IDS)
        else:
            line = random.choice(SUBWAY_LINES)
            driver_id = random.choice(STATION_IDS)
        
        ride_date = start_date + timedelta(days=random.randint(0, 180), 
                                            hours=random.randint(0, 23),
                                            minutes=random.randint(0, 59))
        
        board_area = random.choice(AREAS)
        alight_area = random.choice(AREAS)
        while alight_area == board_area:
            alight_area = random.choice(AREAS)
        
        base_fare = random.choice([2, 3, 4, 5, 6, 7, 8])
        discount = CARD_DISCOUNTS[card['card_type']]
        
        fare = base_fare
        actual_deduction = round(fare * discount, 2)
        
        ride_duration = random.randint(5, 120)
        
        alight_time = ride_date + timedelta(minutes=ride_duration)
        
        status_weights = [95, 2, 3] if ride_type == '公交' else [97, 1, 2]
        status = random.choices(RIDE_STATUSES, weights=status_weights)[0]
        
        payment_method = random.choices(PAYMENT_METHODS, weights=[70, 20, 10])[0]
        
        records.append({
            'card_id': card['card_id'],
            'name': card['name'],
            'card_type': card['card_type'],
            'age_group': card['age_group'],
            'ride_type': ride_type,
            'line': line,
            'board_time': ride_date,
            'alight_time': alight_time,
            'ride_duration': ride_duration,
            'fare': fare,
            'actual_deduction': actual_deduction,
            'driver_id': driver_id,
            'board_area': board_area,
            'alight_area': alight_area,
            'payment_method': payment_method,
            'status': status
        })
    
    df = pd.DataFrame(records)
    
    for idx, row in df.iterrows():
        if random.random() < 0.02:
            df.at[idx, 'actual_deduction'] = round(row['fare'] * random.uniform(0.8, 1.2), 2)
    
    return cards_df, df

def save_data(cards_df, trips_df, output_dir='data'):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    cards_df.to_csv(f'{output_dir}/cards.csv', index=False, encoding='utf-8-sig')
    trips_df.to_csv(f'{output_dir}/trips.csv', index=False, encoding='utf-8-sig')
    print(f"数据已保存至 {output_dir}/ 目录")
    print(f"  - cards.csv: {len(cards_df)} 条持卡人记录")
    print(f"  - trips.csv: {len(trips_df)} 条乘车记录")

if __name__ == '__main__':
    cards_df, trips_df = generate_trip_data(50000)
    save_data(cards_df, trips_df)
    print("\n数据预览:")
    print(trips_df.head())
    print(f"\n数据统计:")
    print(trips_df.info())
