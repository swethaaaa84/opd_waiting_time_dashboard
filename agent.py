from groq import Groq

def run_agent(api_key, tools):
    data = "\n".join(f"{d}: {f()}" for d, f in tools.values())
    client = Groq(api_key=api_key.strip())
    reply = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content":
            "Recommend one OPD staffing change in under 150 words. "
            "Give trade-offs and say the data is synthetic.\n\n" + data}],
    )
    return reply.choices[0].message.content, list(tools)
