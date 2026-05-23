from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Modern conversational AI model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Loading AI Assistant... Please wait.\n")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
)

# Set model to evaluation mode
model.eval()

print("AI Assistant Ready! (type 'exit' to quit)\n")

# Conversation memory
conversation_history = ""

while True:

    # User input
    user_input = input("You: ")

    # Exit chatbot
    if user_input.lower() == "exit":
        print("Bot: Goodbye Ganesh!")
        break

    # Professional system prompt
    prompt = f"""
<|system|>
You are an intelligent AI assistant similar to ChatGPT.
You speak naturally, professionally, and helpfully.
Give meaningful responses and maintain conversation context.

{conversation_history}

<|user|>
{user_input}

<|assistant|>
"""

    # Tokenization
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    # Faster response generation
    with torch.no_grad():

        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode response
    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    # Extract only assistant reply
    if "<|assistant|>" in response:
        response = response.split("<|assistant|>")[-1].strip()

    # Remove unwanted tags
    response = response.replace("<|user|>", "").strip()

    # Print response
    print(f"Bot: {response}\n")

    # Save memory
    conversation_history += f"\nUser: {user_input}\nAssistant: {response}"

    # Keep memory small for speed
    conversation_history = conversation_history[-1500:]