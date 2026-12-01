import os
import subprocess

print("=" * 80)
print("PROJECT STRUCTURE & CODE ANALYSIS")
print("=" * 80)

# 1. Project Directory Structure
print("\n1. DIRECTORY STRUCTURE:")
print("-" * 80)
for root, dirs, files in os.walk('.'):
    # Skip common ignored directories
    dirs[:] = [d for d in dirs if d not in ['.git', '__pycache__', '.ipynb_checkpoints', 'venv', 'env']]
    level = root.replace('.', '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    subindent = ' ' * 2 * (level + 1)
    for file in files:
        if not file.startswith('.'):
            print(f'{subindent}{file}')

# 2. Python Files Content
print("\n\n2. PYTHON FILES CONTENT:")
print("-" * 80)
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in ['.git', '__pycache__', '.ipynb_checkpoints', 'venv', 'env']]
    for file in files:
        if file.endswith('.py'):
            filepath = os.path.join(root, file)
            print(f"\n📄 FILE: {filepath}")
            print("-" * 80)
            try:
                with open(filepath, 'r') as f:
                    print(f.read())
            except Exception as e:
                print(f"Error reading file: {e}")

# 3. Requirements
print("\n\n3. DEPENDENCIES:")
print("-" * 80)
if os.path.exists('requirements.txt'):
    print("\n📋 requirements.txt:")
    with open('requirements.txt', 'r') as f:
        print(f.read())
else:
    print("No requirements.txt found")

if os.path.exists('environment.yml'):
    print("\n📋 environment.yml:")
    with open('environment.yml', 'r') as f:
        print(f.read())

# 4. Dataset Info
print("\n\n4. DATASET STRUCTURE:")
print("-" * 80)
if os.path.exists('data') or os.path.exists('dataset'):
    data_dir = 'data' if os.path.exists('data') else 'dataset'
    for root, dirs, files in os.walk(data_dir):
        level = root.replace(data_dir, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/ ({len(files)} files)')
        if level < 2:
            for d in dirs:
                subindent = ' ' * 2 * (level + 1)
                subdir_path = os.path.join(root, d)
                file_count = sum([len(files) for _, _, files in os.walk(subdir_path)])
                print(f'{subindent}{d}/ ({file_count} files)')
else:
    print("No 'data' or 'dataset' directory found")

# 5. Config files
print("\n\n5. CONFIG FILES:")
print("-" * 80)
config_files = ['config.py', 'config.json', 'config.yaml', '.env', 'settings.py']
for cf in config_files:
    if os.path.exists(cf):
        print(f"\n📋 {cf}:")
        try:
            with open(cf, 'r') as f:
                print(f.read())
        except Exception as e:
            print(f"Error reading: {e}")

# 6. Model info
print("\n\n6. MODEL & WEIGHTS:")
print("-" * 80)
for root, dirs, files in os.walk('.'):
    for file in files:
        if file.endswith(('.h5', '.pkl', '.pth', '.pt', '.onnx')):
            filepath = os.path.join(root, file)
            size = os.path.getsize(filepath) / (1024*1024)
            print(f"Found model: {filepath} ({size:.2f} MB)")

print("\n" + "=" * 80)
print("END OF REPORT")
print("=" * 80)
