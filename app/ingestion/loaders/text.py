

def parse_text(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
        return text
    except Exception as e:
        print(f"Error parsing text file {file_path}: {e}")
        raise e