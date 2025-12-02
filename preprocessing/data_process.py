import os

# ================== 路径配置区域 ==================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'sample')

# 输入文件 (由 sort_interaction_by_enroll_time.py 生成)
INPUT_FILE = os.path.join(DATA_DIR, 'user-course_sort.json')
# 输出文件 (模型读取的数字ID文件)
OUTPUT_FILE = os.path.join(DATA_DIR, 'user-course_sort.txt')
# ================================================

def encode_ids(input_path, output_path):
    # 初始化映射字典
    user_map = {}  # 存储用户ID到数字编码的映射
    course_map = {}  # 存储课程ID到数字编码的映射
    user_code = 1  # 用户编码从1开始
    course_code = 1  # 课程编码从1开始

    output_lines = []

    # 读取输入文件并处理
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 去除首尾空白并按空格分割成两列
            parts = line.strip().split()
            if len(parts) != 2:
                continue  # 跳过格式不正确的行

            user_id, course_id = parts

            # 处理用户ID映射
            if user_id not in user_map:
                user_map[user_id] = user_code
                user_code += 1

            # 处理课程ID映射
            if course_id not in course_map:
                course_map[course_id] = course_code
                course_code += 1

            # 添加编码后的行 (这里用空格分隔，模型读取方便)
            output_lines.append(f"{user_map[user_id]} {course_map[course_id]}")

    # 写入输出文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(output_lines))

    print(f"转换完成，共处理 {len(output_lines)} 条记录")
    print(f"用户总数: {len(user_map)}, 课程总数: {len(course_map)}")
    print(f"生成文件: {output_path}")


if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"错误: 找不到输入文件 {INPUT_FILE}")
        print("请先运行 preprocessing/sort_interaction_by_enroll_time.py")
    else:
        encode_ids(INPUT_FILE, OUTPUT_FILE)