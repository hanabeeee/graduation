import sqlite3
from flask import Flask, jsonify, request # ★ request があることを確認
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

def get_db_connection():
    conn = sqlite3.connect('kitahiroshima.db')
    conn.row_factory = sqlite3.Row
    return conn

# 🌲 GET API (読み込み)
@app.route('/api/inventory', methods=['GET'])
def get_inventory():
    conn = get_db_connection()
    inventory = conn.execute('SELECT * FROM wood_inventory').fetchall()
    conn.close()
    return jsonify([dict(ix) for ix in inventory])

# 🌲 POST API (書き込み)
@app.route('/api/inventory', methods=['POST'])
def add_inventory():
    new_data = request.json
    conn = get_db_connection()
    
    last_id_row = conn.execute('SELECT material_id FROM wood_inventory ORDER BY material_id DESC LIMIT 1').fetchone()
    if last_id_row:
        last_num = int(last_id_row[0].split('-')[1])
        new_id = f"M-{last_num + 1:03}"
    else:
        new_id = "M-001"
    
    conn.execute('''
        INSERT INTO wood_inventory (material_id, wood_type, size_mm, dryness, origin, status, quantity)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        new_id, 
        new_data.get('material', '不明'), 
        new_data.get('size', ''), 
        new_data.get('dryness', ''), 
        new_data.get('origin', ''), 
        new_data.get('status', '在庫あり'), 
        new_data.get('quantity', 0)
    ))
    
    conn.commit()
    conn.close()
    return jsonify({"message": "success", "id": new_id})

##自然学校
@app.route('/api/needs', methods=['POST'])
def add_needs():
    data = request.json or {}
    patient_id = (data.get('patientId') or '').strip()

    if not patient_id:
        return jsonify({"message": "患者IDを入力してください"}), 400

    conn = get_db_connection()
    try:
        # 既存IDの確認
        existing = conn.execute(
            'SELECT 1 FROM patients_needs WHERE patient_id = ?',
            (patient_id,)
        ).fetchone()
        if existing:
            conn.close()
            return jsonify({"message": f"患者ID「{patient_id}」はすでに登録されています"}), 409

        conn.execute('''
            INSERT INTO patients_needs (
                patient_id, paralysis_side, tool_category, rehab_radius, wood_preference, symptoms
            ) VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            patient_id,
            data.get('paralysisSide'),
            data.get('toolCategory'),
            data.get('rehabRadius', ''),
            data.get('wood'),
            data.get('symptom')
        ))
        conn.commit()
        conn.close()
        return jsonify({"message": "success", "patientId": patient_id}), 201

    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"message": f"患者ID「{patient_id}」はすでに登録されています"}), 409


##病院
# 📋 病院の患者ニーズ一覧を取得するAPI (GET)
@app.route('/api/needs', methods=['GET'])
def get_needs():
    conn = get_db_connection()
    rows = conn.execute('SELECT * FROM patients_needs ORDER BY rowid DESC').fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

# 🛠️ 自然学校の制作進捗を取得するAPI (GET)
@app.route('/api/progress', methods=['GET'])
def get_progress():
    conn = get_db_connection()
    rows = conn.execute('SELECT * FROM production_progress ORDER BY updated_at DESC').fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

# 🛠️ 自然学校の制作進捗を登録するAPI (POST)
@app.route('/api/progress', methods=['POST'])
def add_progress():
    data = request.json
    conn = get_db_connection()
    conn.execute('''
        INSERT INTO production_progress (patient_id, tool_name, phase, memo)
        VALUES (?, ?, ?, ?)
    ''', (
        data.get('patientId'),
        data.get('toolName'),
        data.get('progress'),
        data.get('memo', '')
    ))
    conn.commit()
    conn.close()
    return jsonify({"message": "success"})

# 🛠️ 自然学校の制作進捗を更新するAPI (PUT)
@app.route('/api/progress/<int:progress_id>', methods=['PUT'])
def update_progress(progress_id):
    data = request.json
    conn = get_db_connection()
    conn.execute('''
        UPDATE production_progress
        SET patient_id = ?, tool_name = ?, phase = ?, memo = ?, updated_at = CURRENT_TIMESTAMP
        WHERE progress_id = ?
    ''', (
        data.get('patientId'),
        data.get('toolName'),
        data.get('progress'),
        data.get('memo', ''),
        progress_id
    ))
    conn.commit()
    conn.close()
    return jsonify({"message": "updated"})


# 📊 患者IDを軸に全拠点（病院ニーズ・木材在庫・自然学校進捗）を照合するAPI (GET)
@app.route('/api/dashboard/<patient_id>', methods=['GET'])
def get_dashboard_by_patient(patient_id):
    conn = get_db_connection()

    # 1. 病院の患者ニーズを取得
    needs_row = conn.execute(
        'SELECT * FROM patients_needs WHERE patient_id = ?',
        (patient_id,)
    ).fetchone()
    needs_data = dict(needs_row) if needs_row else None

    # 2. 希望樹種に合う木材在庫を検索（希望樹種が入っていれば部分一致で探す）
    wood_list = []
    if needs_data and needs_data.get('wood_preference') and needs_data['wood_preference'] != '指定なし（なんでもいい）':
        base_wood = needs_data['wood_preference'].split(' ')[0]
        wood_rows = conn.execute(
            'SELECT * FROM wood_inventory WHERE wood_type LIKE ?',
            (f'%{base_wood}%',)
        ).fetchall()
        wood_list = [dict(w) for w in wood_rows]

    # 3. 自然学校の最新制作進捗を取得
    progress_row = conn.execute(
        'SELECT * FROM production_progress WHERE patient_id = ? ORDER BY updated_at DESC LIMIT 1',
        (patient_id,)
    ).fetchone()
    progress_data = dict(progress_row) if progress_row else None

    conn.close()

    return jsonify({
        'patientId': patient_id,
        'hospital': needs_data,
        'woods': wood_list,
        'nature': progress_data
    })


if __name__ == '__main__':
    app.run(port=5001, debug=True)

