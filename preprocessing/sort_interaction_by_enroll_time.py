import json
import os
from datetime import datetime

# ================== 路径配置区域 ==================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'sample')

# 输入文件
USER_INFO_FILE = os.path.join(DATA_DIR, 'user.json')
ORIGINAL_INTERACTION_FILE = os.path.join(DATA_DIR, 'user-course.json')
# 输出文件
SORTED_INTERACTION_FILE = os.path.join(DATA_DIR, 'user-course_sort.json')
# ================================================

def sort_interaction_by_enroll_time(user_info_file, interaction_file, output_file):
    """
    按照用户信息文件中的注册时间重新排序交互数据
    """
    # 1. 读取用户信息文件，构建按时间排序的课程列表
    print("正在读取用户信息文件...")
    user_course_order = {}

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

                # 按注册时间排序
                course_time_pairs.sort(key=lambda x: x['enroll_time'])

                # 只保留课程ID，按时间顺序
                user_course_order[user_id] = [pair['course'] for pair in course_time_pairs]

            except json.JSONDecodeError as e:
                print(f"警告: 第{line_num}行JSON解析错误: {e}")
            except KeyError as e:
                # print(f"警告: 第{line_num}行缺少必要字段: {e}")
                pass

    print(f"用户信息文件读取完成，共{len(user_course_order)}个用户")

    # 2. 按照排序后的顺序生成新的交互数据
    print("\n正在生成排序后的交互数据...")

    total_lines = 0
    with open(output_file, 'w', encoding='utf-8') as out_f:
        for user_id, courses in user_course_order.items():
            for course in courses:
                # 写入格式：用户ID <制表符> 课程ID
                out_f.write(f"{user_id}\t{course}\n")
                total_lines += 1

    print(f"排序后的交互数据已保存到: {output_file}")
    print(f"共写入 {total_lines} 行数据")

    return output_file

def main():
    if not os.path.exists(USER_INFO_FILE):
        print(f"错误：找不到文件 {USER_INFO_FILE}")
        return

    try:
        print("开始处理交互数据排序...")
        print("=" * 50)

        output_file = sort_interaction_by_enroll_time(
            USER_INFO_FILE,
            ORIGINAL_INTERACTION_FILE,
            SORTED_INTERACTION_FILE
        )
        print(f"\n处理完成！请继续运行 data_process.py")

    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    main()