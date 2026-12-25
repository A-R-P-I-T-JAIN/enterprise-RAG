from bs4 import BeautifulSoup, Tag

def parse_html(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            html_content = file.read()

        soup = BeautifulSoup(html_content, "html.parser")

        # Remove unnecessary HTML elements
        for junk in soup.find_all(
            ['script', 'style', 'meta', 'noscript', 'iframe', 'svg']
        ):
            junk.decompose()

        # Extract clean text
        text = soup.get_text(separator=" ", strip=True)

        return text

    except Exception as e:
        print(f"Error parsing HTML file {file_path}: {e}")
        raise