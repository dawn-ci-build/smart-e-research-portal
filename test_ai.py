
import asyncio
import os
from dotenv import load_dotenv
from core.ai import init_ai_models, generate_ai_content

load_dotenv()

async def test():
    print("Initializing AI models...")
    init_ai_models()
    
    prompt = "Generate a valid JSON array with one test question: [{\"question\":\"test?\",\"options\":{\"A\":\"yes\",\"B\":\"no\"},\"correct\":\"A\"}]"
    print(f"Sending prompt: {prompt}")
    
    try:
        response = await generate_ai_content(prompt)
        print(f"\nAI Response:\n{response}")
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    asyncio.run(test())
