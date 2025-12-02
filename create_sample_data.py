import json
import os

# ================= 配置区域 =================
# 请在这里填入你本地原始大文件的绝对路径
SOURCE_USER_FILE = r'D:\论文\基线模型\MOOCCube_SAS\data\user.json'
SOURCE_INTER_FILE = r'D:\论文\基线模型\MOOCCube_SAS\data\user-course.json'

# 输出目录（会自动创建在当前目录下的 data/sample）
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sample')


# ===========================================

def create_sample_dataset(num_users=10):
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建目录: {OUTPUT_DIR}")

    target_user_file = os.path.join(OUTPUT_DIR, 'user.json')
    target_inter_file = os.path.join(OUTPUT_DIR, 'user-course.json')

    print("1. 正在筛选符合条件的用户（交互记录 >= 3条）...")

    valid_users = {}  # 存储被选中的用户数据 {user_id: json_line_string}
    selected_user_ids = set()

    # --- 第一步：从 user.json 中挑选用户 ---
    # 为什么要先读 user.json？因为我们需要保证选出来的用户在两个文件里都有
    with open(SOURCE_USER_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                # 关键筛选条件：模型要求至少3条记录才能划分 train/test
                if len(data.get('course_order', [])) >= 3:
                    user_id = data['id']
                    valid_users[user_id] = line
                    selected_user_ids.add(user_id)

                    if len(selected_user_ids) >= num_users:
                        break
            except Exception as e:
                continue

    print(f"   已选中 {len(selected_user_ids)} 个用户: {list(selected_user_ids)}")

    # --- 第二步：写入 user.json 样例 ---
    with open(target_user_file, 'w', encoding='utf-8') as f:
        for uid in selected_user_ids:
            f.write(valid_users[uid])
    print(f"2. 已生成样例用户文件: {target_user_file}")

    # --- 第三步：从 user-course.json 提取对应的交互记录 ---
    print("3. 正在提取对应的交互记录...")
    matched_lines = []

    with open(SOURCE_INTER_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 1:
                u_id = parts[0]
                # 只有当这个用户是我们选中的用户时，才保留这条记录
                if u_id in selected_user_ids:
                    matched_lines.append(line)

    with open(target_inter_file, 'w', encoding='utf-8') as f:
        f.writelines(matched_lines)

    print(f"4. 已生成样例交互文件: {target_inter_file}")
    print(f"   共写入 {len(matched_lines)} 条交互记录")
    print("\n✅ 成功！请将 data/sample/ 文件夹上传到 GitHub。")


if __name__ == '__main__':
    # 简单的文件存在性检查
    if not os.path.exists(SOURCE_USER_FILE) or not os.path.exists(SOURCE_INTER_FILE):
        print("错误：找不到原始文件，请修改代码中的 SOURCE_USER_FILE 路径！")
    else:
        create_sample_dataset()