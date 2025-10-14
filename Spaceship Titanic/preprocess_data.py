import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def preprocess_data(param_data): # params : Data, flag
    data = param_data.copy()
    # 파생변수 생성
    # PassengerId에서 GroopId, MemberId 추출
    data['GroopId'] = data['PassengerId'].str.split('_').str[0]
    data['MemberId'] = data['PassengerId'].str.split('_').str[1].astype(int)

    # GroopId별 Member 수
    group_size = data['GroopId'].value_counts()
    data['GroupSize'] = data['GroopId'].map(group_size)
    data['IsAlone'] = (data['GroupSize'] == 1).astype(int)

    # Cabin에서 Deck, CabinNum, Side 추출
    cabin_split = data['Cabin'].str.split('/', expand=True)
    data['Deck'] = cabin_split[0]
    data['CabinNum'] = pd.to_numeric(cabin_split[1], errors='coerce')
    
    #지출 관련 변수 TotalSpending, NoSpending 파생변수 생성
    spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    data['TotalSpending'] = data[spending_cols].sum(axis=1)
    data['NoSpending'] = (data['TotalSpending'] == 0).astype(int)

    # Age를 기준으로 AgeGroup 파생변수 생성
    data['AgeGroup'] = pd.cut(data['Age'], 
                              bins=[0, 12, 18, 35, 60, 120], 
                              labels=['Child', 'Teen', 'Young' ,'Adult', 'Senior'], 
                              include_lowest=True)
    
    print(f"   - 그룹 크기 분포: {data['GroupSize'].value_counts().sort_index().to_dict()}")
    print(f"   - 지출 없는 승객: {data['NoSpending'].sum()}명 ({data['NoSpending'].mean()*100:.1f}%)")
    
    # ====== 결측치 처리 ======

    # 결측값 확인
    missing_before = data.isna().sum().sum() #데이터 결측치 확인
    print(f"   - 결측치 개수 (처리 전): {missing_before}")

    # CryoSleep과 지출의 논리적 관계 활용
    # CryoSleep이 True인 경우 지출이 0이어야 함
    cryo_spending_mask = data['CryoSleep'] == 'True'
    for col in spending_cols:
        data.loc[cryo_spending_mask , col ] = data.loc[cryo_spending_mask , col ].fillna(0)
    
    # 지출이 모두 0인경우 CryoSleep이 True여야 함
    no_spending_mask = data[spending_cols].sum(axis=1) == 0
    data.loc[no_spending_mask & data['CryoSleep'].isna(), 'CryoSleep'] = 'True'

    # 그룹내 정보 활용 -> 같은 그룹이면 도착지와 목적지가 같음 
    for col in ['HomePlanet', 'Destination']:
        data[col] = data.groupby('GroopId')[col].transform(
            lambda x: x.fillna(x.mode().iloc[0] 
                               if not x.mode().empty 
                               else x.fillna(method = 'ffill')))
    
    # 범주형 변수 - 최빈값으로 채우기
    cat_cols = ['HomePlanet', 'CryoSleep', 'Cabin', 'Destination', 'VIP', 'Deck', 'Side', 'AgeGroup']
    for col in cat_cols:
        if col in data.columns and data[col].isna().any():
            mode_value = data[col].mode().iloc[0] if not data[col].mode().empty else 'Unknown'
            data[col].fillna(mode_value, inplace=True)
            # 최빈값으로 결측치 채움, 최빈값이 없으면 'Unknown'으로 채움
    
    # 수치형 변수 - 그룹 내 중앙값으로 채우기
    num_cols =  ['Age','CabinNum'] + spending_cols
    for col in num_cols:
        if col in data.columns and data[col].isna().any():
            median_value = data[col].median()
            data[col].fillna(median_value, inplace=True)
            # 중앙값으로 결측치 채움
    
    # 결측치 처리 후 TotalSpending 재계산
    data['TotalSpending'] = data[spending_cols].sum(axis=1)
    data['NoSpending'] = (data['TotalSpending'] == 0).astype(int)
    missing_after = data.isna().sum().sum() #데이터 결측치 확인
    print(f"   - 결측치 개수 (처리 후): {missing_after}")

    # ======= 이상치 처리 ======
    def cap_outliers(series, method='iqr'):
        if method == 'iqr': # IQR 사용 
            # 왜 Q1에서 -1.5*IQR, Q3에서 +1.5*IQR을 벗어나는 값을 이상치로 간주
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
        elif method == 'percentile': # 1%, 99% 분위수 사용 
            lower_bound = series.quantile(0.01)
            upper_bound = series.quantile(0.99)
        else: # 예외처리 
            raise ValueError("Method must be 'iqr' or 'percentile'")
        # IQR이 크면 데이터가 넓게 퍼져있다는 의미이므로, IQR이 작으면 데이터가 집중되어 있다는 의미
        return series.clip(lower=lower_bound, upper=upper_bound)
    
    # 지출변수도 이상치 처리
    outlier_capped = 0
    for col in spending_cols + ['TotalSpending']:
        original_max = data[col].max()
        data[col] = cap_outliers(data[col],method='percentile')
        new_max = data[col].max()
        if original_max != new_max:
            outlier_capped += 1
    print(f"   -{col}: 이상치 처리된 변수 개수: {original_max:.0f} -> {new_max:.0f} ({outlier_capped}개 변수)")

    # ===범주형 변수 인코딩===
    for col in ['CryoSleep', 'VIP']:
        if col in data.columns:
            data[col] = (data[col] == 'True').astype(int)
            # True/False를 1/0으로 변환

    #Side 인코딩
    if 'Side' in data.columns:
        data['Side'] = data['Side'].map({'P':1, 'S':0}).astype(int)
        # P:1, S:0으로 변환
    
    #다중 범주 변수 인코딩
    cat_for_onehot = ['HomePlanet', 'Destination', 'Deck', 'AgeGroup']

    for col in cat_for_onehot:
        if col in data.columns:
            data[col] = data[col].astype(str)  # str 타입으로 변환
            # One-Hot Encoding 수행
            dummies = pd.get_dummies(data[col], prefix=col, drop_first=True)
            data = pd.concat([data, dummies], axis=1)
            data.drop(col, axis=1, inplace=True)  # 원본 열 삭제
    print(f"   - 원-핫 인코딩 후 데이터 column: {data.shape[1]} columns")

    # ===불필요한 columns(열) 제거===
    # cols_to_drop = ['PassengerId', 'Cabin', 'GroopId', 'Name']
    cols_to_drop = ['Cabin', 'GroopId', 'Name']
    cols_to_drop = [col for col in cols_to_drop if col in data.columns]
    data.drop(cols_to_drop, axis=1 ,inplace=True)#제거된 columns 확인
    print(f"   - 불필요한 열 제거 후 데이터 column: {data.shape[1]} columns")

    # ===특성 스케일링===
    # 스케일링 할 수치형 컬럼들 선택
    numeric_features = ['Age', 'CabinNum', 'MemberId', 'GroupSize','TotalSpending'] + spending_cols
    numeric_features = [col for col in numeric_features if col in data.columns]

    #Trasform log1p 로그 변환
    for col in spending_cols + ['TotalSpending']:
        if col in data.columns:
            data[f'{col}_log'] = np.log1p(data[col])

    return data

def scale_features(X_train,X_test,numeric_features):
    scaler = StandardScaler()
    scaler.fit(X_train[numeric_features])
    #훈련데이터 변환
    X_train_scaled = X_train.copy()
    X_train_scaled[numeric_features] = scaler.transform(X_train[numeric_features])
    
    #테스트데이터 변환(훈련데이터 기준 평균/표준편차 사용)
    X_test_scaled = X_test.copy()
    X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])
    return X_train_scaled, X_test_scaled , scaler

if __name__ == "__main__":
    # 데이터 불러오기
    train_data = pd.read_csv("./data/train.csv")
    test_data = pd.read_csv("./data/test.csv")
    
    target = train_data['Transported'].astype(int)
    train_data = train_data.drop('Transported', axis=1)

    print("=== Train Data Preprocessing ===")
    train_processed = preprocess_data(train_data)
    print("\n=== Test Data Preprocessing ===")
    test_processed = preprocess_data(test_data)
    
    # 특성과 타겟 분리
    X = train_processed
    y = target
    
    # 훈련/검증 데이터 분리
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
   # 스케일링할 특성 선택
    numeric_features = ['Age', 'CabinNum', 'MemberId', 'GroupSize', 'TotalSpending'] + \
                      ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    numeric_features = [col for col in numeric_features if col in X_train.columns]
    
    # 훈련/검증 데이터 스케일링
    X_train_scaled, X_val_scaled, scaler = scale_features(X_train, X_val, numeric_features)
    
    # 테스트 데이터도 스케일링 
    X_test = test_processed.copy()
    X_test_scaled = X_test.copy()
    X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])
    
    # 스케일링된 데이터 저장
    base_path = "./data/"
    
    X_train_scaled.to_csv(base_path + "X_train.csv", index=False)
    X_val_scaled.to_csv(base_path + "X_val.csv", index=False)
    y_train.to_csv(base_path + "y_train.csv", index=False)
    y_val.to_csv(base_path + "y_val.csv", index=False)
    X_test_scaled.to_csv(base_path + "X_test.csv", index=False)
    
    # PassengerId 저장 (제출 파일용)
    test_data[['PassengerId']].to_csv(base_path + "test_ids.csv", index=False)
    print("전처리된 데이터가 저장되었습니다.")