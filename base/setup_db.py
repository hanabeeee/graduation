import sqlite3

# データベースに接続（ファイルが無ければ自動で新規作成されます）
conn = sqlite3.connect('kitahiroshima.db')
cursor = conn.cursor()

# 1. 大内林業の木材在庫テーブル (wood_inventory) の作成
cursor.execute('''
CREATE TABLE IF NOT EXISTS wood_inventory (
    material_id TEXT PRIMARY KEY,
    wood_type TEXT,
    size_mm TEXT,
    dryness TEXT,
    origin TEXT,
    status TEXT,
    quantity INTEGER
)
''')

# 既存のデータを一度リセットして、最新のダミーデータを投入
cursor.execute('DELETE FROM wood_inventory')
wood_data = [
    ('M-001', 'ヒノキ (針葉樹)', '30×120×2000', '乾 (~20%)', '北広島町', '在庫あり', 45),
    ('M-002', 'スギ (針葉樹・軽量)', '25×100×1800', '中 (20~30%)', '安芸太田町', '加工中', 12),
    ('M-003', 'クリ (広葉樹・機器用)', '40×150×1500', '乾 (~20%)', '三次市', '在庫あり', 8),
    ('M-004', 'ケヤキ (広葉樹・高強度)', '35×130×1200', '乾 (~20%)', '庄原市', '在庫わずか', 2),
    ('M-005', 'アベマキ (広葉樹)', '30×100×1500', '生 (30%~)', '北広島町', '入荷予定', 0)
]
cursor.executemany('''
    INSERT INTO wood_inventory (material_id, wood_type, size_mm, dryness, origin, status, quantity)
    VALUES (?, ?, ?, ?, ?, ?, ?)
''', wood_data)

# 2. 病院の患者ニーズテーブル (patients_needs) の作成
cursor.execute('''
CREATE TABLE IF NOT EXISTS patients_needs (
    patient_id TEXT PRIMARY KEY,
    paralysis_side TEXT,
    tool_category TEXT,
    rehab_radius TEXT,
    wood_preference TEXT,
    symptoms TEXT
)
''')

conn.execute('''
CREATE TABLE IF NOT EXISTS production_progress (
    progress_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    tool_name TEXT,
    phase TEXT,
    memo TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
''')

# 変更を保存してデータベースを閉じる
conn.commit()
conn.close()

print("✅ データベース（kitahiroshima.db）の構築と初期データの投入が完了しました！")
