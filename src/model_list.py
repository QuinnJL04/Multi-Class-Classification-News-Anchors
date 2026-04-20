import anthropic

client = anthropic.Anthropic()
page = client.models.list()
breakpoint()
print(page)
