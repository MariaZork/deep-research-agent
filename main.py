from backend.llm.provider import get_llm

llm = get_llm("default")

resp = llm.invoke("Say OK if you can read this.")
print(resp.content)
