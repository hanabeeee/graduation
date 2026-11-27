import sqlite3

# 1. データベースファイルを作成・接続（kitahiroshima.db が自動生成されます）
conn = sqlite3.connect('kitahiroshima.db')
cursor = conn.cursor()

# 2. テーブル定義（新資料の連携仕様を反映）
cursor.executescript('''
-- 患者・選定ニーズ（北広島病院・てごナース）
CREATE TABLE IF NOT EXISTS patients_needs (
    patient_id TEXT PRIMARY KEY,
    paralysis_side TEXT,
    tool_type TEXT,
    rehab_radius TEXT,
    requested_wood TEXT,
    symptoms TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 木材在庫・流通管理（大内林業・芸北せどやま市場）
CREATE TABLE IF NOT EXISTS wood_inventory (
    material_id TEXT PRIMARY KEY,
    wood_type TEXT,
    size_mm TEXT,
    origin TEXT,
    dryness TEXT,
    quantity INTEGER,
    status TEXT
);
''')

# 3. 新資料のサンプルデータを実際に登録（INSERT）
cursor.executemany('''
INSERT OR REPLACE INTO wood_inventory VALUES (?, ?, ?, ?, ?, ?, ?)
''', [
    ('M-001', 'ヒノキ', '30×120×2000', '北広島町', '乾 (~20%)', 45, '在庫あり'),
    ('M-002', 'スギ', '25×100×1800', '安芸太田町', '中 (20~30%)', 12, '加工中'),
    ('M-003', 'クリ', '40×150×1500', '三次市', '乾 (~20%)', 8, '在庫あり')
])

cursor.execute('''
INSERT OR REPLACE INTO patients_needs VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
''', ('PT-2026-005', '右麻痺', '上肢リハビリ機器', 'R65', 'クリ', '健側で患側を回す訓練'))

conn.commit()

# 4. 登録されたデータを抽出して表示（SELECT）
print("=== 🌲 木材データベース (wood_inventory) ===")
for row in cursor.execute('SELECT * FROM wood_inventory'):
    print(row)

print("\n=== 📋 患者ニーズデータベース (patients_needs) ===")
for row in cursor.execute('SELECT * FROM patients_needs'):
    print(row)

conn.close()
print("\n✅ データベースの作成と初期データ投入に成功しました！(kitahiroshima.db)")
