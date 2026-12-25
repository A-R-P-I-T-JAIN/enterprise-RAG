from unstructured.partition.auto import partition

def parse_office(file_path: str):
    try:
        elements = partition(file_path)
        text = "\n".join([element.text for element in elements if hasattr(element, "text")])
        return text
    except Exception as e:
        print(f"Error parsing Office file {file_path}: {e}")
        raise e