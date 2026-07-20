from datetime import datetime
from langchain_classic.tools import Tool

#save our query results as a text file
def save_as_text(data: str, filename: str = "research_output.txt"):

    #what was the day,month,year, hours, min, sec of my query
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

        return f"Data successfully saved to {filename}"

#custom tool to use our file save feature
save_tool = Tool(
    name="save_text_to_file",
    func=save_as_text,
    description="Saves structured research data to a text file",
)
