
import sqlite3

# Mapping of common paper titles to their real metadata
METADATA_FIX = {
    "Attention Is All You Need": {"authors": "Vaswani et al.", "year": "2017", "category": "ML / AI"},
    "Deep Residual Learning for Image Recognition": {"authors": "He et al.", "year": "2016", "category": "ML / AI"},
    "Generative Adversarial Networks": {"authors": "Goodfellow et al.", "year": "2014", "category": "ML / AI"},
    "BERT: Pre-training of Deep Bidirectional Transformers": {"authors": "Devlin et al.", "year": "2018", "category": "NLP"},
    "Language Models are Few-Shot Learners": {"authors": "Brown et al.", "year": "2020", "category": "NLP"},
    "You Only Look Once: Real-Time Object Detection": {"authors": "Redmon et al.", "year": "2016", "category": "Computer Vision"},
    "An Image is Worth 16x16 Words: Transformers for Image Recognition": {"authors": "Dosovitskiy et al.", "year": "2020", "category": "Computer Vision"},
    "Highly Accurate Protein Structure Prediction with AlphaFold": {"authors": "Jumper et al.", "year": "2021", "category": "Bioinformatics"},
    "MapReduce: Simplified Data Processing on Large Clusters": {"authors": "Dean & Ghemawat", "year": "2004", "category": "Systems"},
    "Spanner: Google's Globally Distributed Database": {"authors": "Corbett et al.", "year": "2012", "category": "Systems"},
    "Bitcoin: A Peer-to-Peer Electronic Cash System": {"authors": "Nakamoto", "year": "2008", "category": "Security"},
    "Raft: Understandable Consensus Algorithm": {"authors": "Ongaro et al.", "year": "2014", "category": "Systems"},
    "Dynamo: Amazon's Highly Available Key-value Store": {"authors": "DeCandia et al.", "year": "2007", "category": "Systems"},
    "Word2Vec: Efficient Estimation of Word Representations": {"authors": "Mikolov et al.", "year": "2013", "category": "NLP"},
    "T5: Exploring the Limits of Transfer Learning": {"authors": "Raffel et al.", "year": "2019", "category": "NLP"},
    "YOLOv3: An Incremental Improvement": {"authors": "Redmon & Farhadi", "year": "2018", "category": "Computer Vision"},
    "RoBERTa: A Robustly Optimized BERT Pretraining Approach": {"authors": "Liu et al.", "year": "2019", "category": "NLP"},
    "CLIP: Learning Transferable Visual Models From Natural Language Supervision": {"authors": "Radford et al.", "year": "2021", "category": "Computer Vision"},
    "Diffusion Models Beat GANs on Image Synthesis": {"authors": "Dhariwal & Nichol", "year": "2021", "category": "Computer Vision"},
    "XLNet: Generalized Autoregressive Pretraining for Language Understanding": {"authors": "Yang et al.", "year": "2019", "category": "NLP"},
    "Mapreduce Simplified Data Processing": {"authors": "Dean & Ghemawat", "year": "2004", "category": "Systems"},
    "Bigtable Distributed Storage": {"authors": "Chang et al.", "year": "2006", "category": "Systems"},
    "Gpt3 Language Models": {"authors": "Brown et al.", "year": "2020", "category": "ML / AI"},
    "Xlnet Generalized Autoregressive": {"authors": "Yang et al.", "year": "2019", "category": "NLP"},
    "Spanner Google Globally Distributed": {"authors": "Corbett et al.", "year": "2012", "category": "Systems"},
    "Dqn Playing Atari Deep Reinforcement": {"authors": "Mnih et al.", "year": "2015", "category": "ML / AI"},
    "Bert Pretraining Transformers": {"authors": "Devlin et al.", "year": "2018", "category": "NLP"},
    "Reinforcement Learning From Human Feedback": {"authors": "Ouyang et al.", "year": "2022", "category": "ML / AI"},
    "Word2Vec Efficient Estimation": {"authors": "Mikolov et al.", "year": "2013", "category": "NLP"},
    "Diffusion Models Beat Gans": {"authors": "Dhariwal & Nichol", "year": "2021", "category": "Computer Vision"},
    "Vit Image Worth 16X16 Words": {"authors": "Dosovitskiy et al.", "year": "2020", "category": "Computer Vision"},
    "Roberta Robustly Optimized Bert": {"authors": "Liu et al.", "year": "2019", "category": "NLP"},
    "Raft Consensus Algorithm": {"authors": "Ongaro et al.", "year": "2014", "category": "Systems"},
    "Chain Of Thought Prompting": {"authors": "Wei et al.", "year": "2022", "category": "ML / AI"},
    "T5 Exploring Transfer Learning": {"authors": "Raffel et al.", "year": "2019", "category": "NLP"},
    "Dynamo Amazons Highly Available": {"authors": "DeCandia et al.", "year": "2007", "category": "Systems"},
    "Yolo Real Time Object Detection": {"authors": "Redmon et al.", "year": "2016", "category": "Computer Vision"},
    "Resnet Deep Residual Learning": {"authors": "He et al.", "year": "2016", "category": "ML / AI"},
    "Clip Learning Transferable Visual": {"authors": "Radford et al.", "year": "2021", "category": "Computer Vision"},
    "Gan Generative Adversarial Nets": {"authors": "Goodfellow et al.", "year": "2014", "category": "ML / AI"},
    "Towards Deep Learning Models Resistant": {"authors": "Madry et al.", "year": "2017", "category": "Security"},
    "Llama Open Efficient Foundation": {"authors": "Touvron et al.", "year": "2023", "category": "ML / AI"},
    "Alphago Mastering Game Go": {"authors": "Silver et al.", "year": "2016", "category": "ML / AI"},
}

def fix_metadata():
    conn = sqlite3.connect("./users.db")
    cur = conn.cursor()
    
    updated = 0
    for title, meta in METADATA_FIX.items():
        cur.execute("""
            UPDATE papers 
            SET authors = ?, year = ?, category = ? 
            WHERE title = ? AND (authors = 'Unknown' OR authors IS NULL)
        """, (meta["authors"], meta["year"], meta["category"], title))
        if cur.rowcount > 0:
            updated += cur.rowcount
            print(f"✅ Fixed metadata for: {title}")

    conn.commit()
    conn.close()
    print(f"\n✨ Fixed {updated} paper records.")

if __name__ == "__main__":
    fix_metadata()
