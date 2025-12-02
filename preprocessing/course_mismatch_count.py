import json
import os
from datetime import datetime

# ================== 路径配置区域 ==================
# 获取当前脚本所在文件夹 (preprocessing)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (MOOC-SASRec-Recommender)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
# 定位到 data/sample 文件夹
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'sample')

# 指定具体文件路径
USER_INFO_FILE = os.path.join(DATA_DIR, 'user.json')
INTERACTION_FILE = os.path.join(DATA_DIR, 'user-course.json')
# ================================================

def check_files_consistency(user_info_file, interaction_file):
    """
    检查两个文件的用户一致性和交互数据排序
    """

    # 1. 读取用户信息文件
    print("正在读取用户信息文件...")
    user_info_data = {}

    with open(user_info_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                user_data = json.loads(line.strip())
                user_id = user_data['id']

                # 创建课程和时间对应的列表
                course_time_pairs = []
                for course, enroll_time in zip(user_data['course_order'], user_data['enroll_time']):
                    course_time_pairs.append({
                        'course': course,
                        'enroll_time': datetime.strptime(enroll_time, '%Y-%m-%d %H:%M:%S')
                    })

                # 按时间排序
                course_time_pairs.sort(key=lambda x: x['enroll_time'])

                user_info_data[user_id] = {
                    'name': user_data['name'],
                    'courses_by_time': [pair['course'] for pair in course_time_pairs],
                    'enroll_times': [pair['enroll_time'] for pair in course_time_pairs],
                    'raw_courses': user_data['course_order'],
                    'raw_times': user_data['enroll_time']
                }

            except json.JSONDecodeError as e:
                print(f"警告: 第{line_num}行JSON解析错误: {e}")
            except KeyError as e:
                print(f"警告: 第{line_num}行缺少必要字段: {e}")

    print(f"用户信息文件读取完成，共{len(user_info_data)}个用户")

    # 2. 读取交互数据文件
    print("\n正在读取交互数据文件...")
    interaction_data = {}

    with open(interaction_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    user_id = parts[0].strip()
                    course = parts[1].strip()

                    if user_id not in interaction_data:
                        interaction_data[user_id] = []

                    interaction_data[user_id].append(course)

            except Exception as e:
                print(f"警告: 第{line_num}行解析错误: {e}")

    print(f"交互数据文件读取完成，共{len(interaction_data)}个用户")

    # 3. 检查用户一致性
    print("\n" + "=" * 50)
    print("用户一致性检查")
    print("=" * 50)

    user_info_ids = set(user_info_data.keys())
    interaction_ids = set(interaction_data.keys())

    # 只在用户信息文件中出现的用户
    only_in_user_info = user_info_ids - interaction_ids
    # 只在交互文件中出现的用户
    only_in_interaction = interaction_ids - user_info_ids
    # 两个文件都存在的用户
    common_users = user_info_ids & interaction_ids

    print(f"用户信息文件中的用户数: {len(user_info_ids)}")
    print(f"交互数据文件中的用户数: {len(interaction_ids)}")
    print(f"两个文件共有的用户数: {len(common_users)}")

    if only_in_user_info:
        print(f"\n只在用户信息文件中出现的用户 ({len(only_in_user_info)}个):")
        # 防止数量太多刷屏，只显示一部分
        for user_id in list(only_in_user_info)[:5]:
            print(f"  {user_id}")

    if only_in_interaction:
        print(f"\n只在交互数据文件中出现的用户 ({len(only_in_interaction)}个):")
        for user_id in list(only_in_interaction)[:5]:
            print(f"  {user_id}")

    # 4. 检查交互数据排序
    print("\n" + "=" * 50)
    print("交互数据排序检查")
    print("=" * 50)

    correct_order_count = 0
    incorrect_order_count = 0
    course_mismatch_count = 0

    for user_id in common_users:
        user_courses_from_info = user_info_data[user_id]['courses_by_time']
        user_courses_from_interaction = interaction_data[user_id]

        # 检查课程集合是否一致（不考虑顺序）
        if set(user_courses_from_info) != set(user_courses_from_interaction):
            course_mismatch_count += 1
            continue

        # 检查顺序是否一致
        if user_courses_from_info == user_courses_from_interaction:
            correct_order_count += 1
        else:
            incorrect_order_count += 1

    # 5. 输出总结报告
    print("\n" + "=" * 50)
    print("检查结果总结")
    print("=" * 50)

    print(f"用户一致性:")
    print(f"  ✓ 两个文件共有的用户: {len(common_users)}")
    print(f"  ⚠ 只在用户信息文件中的用户: {len(only_in_user_info)}")
    print(f"  ⚠ 只在交互数据文件中的用户: {len(only_in_interaction)}")

    print(f"\n交互数据排序:")
    print(f"  ✓ 顺序正确的用户: {correct_order_count}")
    print(f"  ✗ 顺序不正确的用户: {incorrect_order_count}")
    print(f"  ⚠ 课程不匹配的用户: {course_mismatch_count}")

    return {
        'common_users': common_users,
        'only_in_user_info': only_in_user_info,
        'only_in_interaction': only_in_interaction,
        'correct_order_count': correct_order_count,
        'incorrect_order_count': incorrect_order_count,
        'course_mismatch_count': course_mismatch_count
    }

def main():
    # 检查文件是否存在
    if not os.path.exists(USER_INFO_FILE) or not os.path.exists(INTERACTION_FILE):
        print(f"错误: 找不到数据文件！")
        print(f"请检查以下路径是否存在:\n1. {USER_INFO_FILE}\n2. {INTERACTION_FILE}")
        print("如果是第一次运行，请先运行 create_sample_data.py 生成数据。")
        return

    try:
        result = check_files_consistency(USER_INFO_FILE, INTERACTION_FILE)
    except Exception as e:
        print(f"运行错误: {e}")

if __name__ == "__main__":
    main()