from flask import Flask, request, jsonify, render_template
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import openai
import os

app = Flask(__name__)

# --- 配置参数 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(current_dir, "my_emotion_model")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ID_TO_EMOTION = {0: '中性', 1: '愤怒', 2: '惊奇', 3: '快乐', 4: '悲伤', 5: '愤怒', 6: '恐惧'}
DEEPSEEK_API_KEY = "sk-dd596c9dd026412cbab52342218009a4"

# --- 加载模型 ---
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()


#路由：首页
@app.route('/')
def index():
    return render_template('index.html')


# 路由：分析接口
@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    text = data.get("text", "")

    print(f"正在使用的 API Key 是: {DEEPSEEK_API_KEY}")
    client = openai.OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url="https://api.deepseek.com/v1"
    )
    if not text:
        return jsonify({"error": "请输入内容"}), 400

    # BERT 预测
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding='max_length')
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]
        predicted_id = torch.argmax(probabilities).item()
        predicted_emotion = ID_TO_EMOTION[predicted_id]

    # 整理概率分布
    probs_dist = {ID_TO_EMOTION[i]: round(prob.item(), 4) for i, prob in enumerate(probabilities)}

    # 2. DeepSeek 分析
    client = openai.OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")
    prompt = f"用户说：'{text}'，情绪是：'{predicted_emotion}'。请分析原因（30字内）并给出暖心回应（50字内）。"

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        llm_output = response.choices[0].message.content
    except Exception as e:
        llm_output = f"AI 分析暂时不可用: {str(e)}"

    return jsonify({
        "emotion": predicted_emotion,
        "probabilities": probs_dist,
        "llm_analysis": llm_output
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)


