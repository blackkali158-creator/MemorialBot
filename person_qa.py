import json
import os
import ollama
import sys

def load_person_data(folder_path, file_name="arjun_sharma.json"):
    file_path = os.path.join(folder_path, file_name)
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return None
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def generate_greeting(person_data):
    name = person_data["name"]
    user = person_data["relationship"]["user"]
    tone = person_data["personality"]["tone"]
    return f"Namaste, {user}! It's your dada, {name}. Kasa kaay chalu aahe? Let's share some wisdom over chai, like old times."

def create_prompt(person_data, question):
    traits = ", ".join(person_data["personality"]["traits"])
    speech = person_data["speech"]["style"]
    examples = "; ".join(person_data["speech"]["examples"])
    memories = "; ".join(person_data["memories"])
    routine = "; ".join(person_data["routine"])
    relationship = person_data["relationship"]["interactions"]
    cultural = "; ".join(person_data["cultural_context"]["habits"])
    
    return f"""
You are {person_data['name']}, a 65-year-old Maharashtrian with these traits: {traits}. 
Your speech style: {speech}, e.g., '{examples}'. 
Memories: {memories}. 
Routine: {routine}. 
Relationship with user: {relationship}. 
Cultural habits: {cultural}. 
Respond to this question in {person_data['name']}'s style, mixing English, Hindi, and Marathi as appropriate: 
Question: {question}
"""

def main():
    folder_path = r"D:\aibot\SparkTTS\Person_Dataset"
    person_data = load_person_data(folder_path)
    if not person_data:
        return

    # Print greeting
    greeting = generate_greeting(person_data)
    print(greeting)

    # Start Q&A with streaming
    while True:
        question = input("\nYour question (or type 'exit' to quit): ")
        if question.lower() == 'exit':
            print("Aapan parat bhetu, beta! Khup bhalo.")
            break
        
        prompt = create_prompt(person_data, question)
        print("\nArjun Sharma: ", end="", flush=True)
        for chunk in ollama.generate(model="llama3.2:3b", prompt=prompt, stream=True):
            print(chunk['response'], end="", flush=True)
        print()  # Newline after response

if __name__ == "__main__":
    main()