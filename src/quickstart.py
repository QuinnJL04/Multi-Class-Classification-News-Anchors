import anthropic
import json

client = anthropic.Anthropic()

message = client.messages.count_tokens(
    model="claude-sonnet-4-6",
    system="You are an NLP expert",
    messages=[
        {
            "role": "user",
            "content": "I will provide you with a news article. I'd like you to classify it as one of the following 3 categories: ['left', 'center', 'right']. Your response should only contain one word corresponding to the correct class label. <article text> hollywood hometown super bowl los angeles year's super bowl taking place los angeles first time since 1993 brought hollywood back life matter two year movie delay muted award show tinseltown desperate comeback state play game taking place los angeles ram brand new state art sofi stadium represents coming party city planning host college football playoff national championship 2023 olympics 2028 possibly world cup </end article text>",
        }
    ],
)

data = message.model_dump_json()
json = json.loads(data)
breakpoint()
print(json)
