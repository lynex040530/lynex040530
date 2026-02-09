import os
import re
import networkx as nx
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import spacy
from typing import List, Dict, Tuple
import json
from openai import OpenAI
import time  # 新增：计时用

# 设置GPU（关键：让torch使用GPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

class HippoRAG:
    def __init__(self, model_name="bert-base-uncased"):
        self.graph = nx.DiGraph()
        self.entity_embeddings = {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # 关键：将模型移到GPU
        self.encoder = AutoModel.from_pretrained(model_name).to(device)
        self.entity_to_docs = {}
        self.name_to_entity = {}
        self.doc_embeddings = {}

        # 预加载spaCy（只加载一次）
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except Exception as e:
            print(f"error: spaCy failed ({e})")
            self.nlp = None

        # 统一配置API（只初始化一次客户端）
        self.api_config = {
            "api_key": "gpustack_1167a1638cfb582c_3d1efaa019295ab091d7f68794b92228",
            "base_url": "http://39.106.153.140:13080/v1",
            "model_name": "bge-m3"
        }
        self.openai_client = OpenAI(
            api_key=self.api_config["api_key"],
            base_url=self.api_config["base_url"]
        )

    def build_knowledge_graph(self, documents: List[Dict]):
        start_time = time.time()  # 计时
        all_entities = set()  # 收集所有实体，用于批量计算嵌入
        doc_texts = []  # 收集文档文本，批量计算嵌入

        # 第一步：先构建图，收集所有实体和文档文本
        for doc_id, doc in enumerate(documents):
            text = doc["text"]
            doc_texts.append(text)
            entities = self._extract_entities(text)
            relations = self._extract_relations(text, entities)

            for entity in entities:
                self._add_entity(entity, doc_id)
                all_entities.add(entity)

            for head, relation, tail in relations:
                self._add_relation(head, relation, tail)

        # 第二步：批量计算文档嵌入（替代原来的逐个计算）
        self.doc_embeddings = self._batch_get_text_embeddings(doc_texts)
        # 第三步：批量计算实体嵌入（核心优化：一次请求处理所有实体）
        self._batch_compute_entity_embeddings(list(all_entities))

        end_time = time.time()
        print(f"\n图谱构建耗时: {end_time - start_time:.2f} 秒")
        print(f"entities: {len(self.graph.nodes)}")
        print(f"relations: {len(self.graph.edges)}")

    def _extract_entities(self, text: str) -> List[str]:
        entities = set()

        if self.nlp is not None:
            doc = self.nlp(text)
            # 优化：一次性筛选实体类型
            valid_ent_labels = {"PERSON", "ORG", "GPE", "PRODUCT", "NORP", "LANGUAGE", "FAC", "LOC", "DATE"}
            entities.update([ent.text for ent in doc.ents if ent.label_ in valid_ent_labels])
            # 优化：一次性筛选词性
            valid_pos = {"NOUN", "PROPN", "ADJ"}
            entities.update([token.text for token in doc if token.pos_ in valid_pos and len(token.text) > 1 and not token.text.isdigit()])

        # 优化：合并正则匹配，减少重复计算
        special_patterns = [
            r"\b\d+\s*[+\-*/]\s*\d+\b",  # 数学
            r"\b[A-Za-z]+\-[A-Za-z]+\b",  # 连字符单词
            r"\b(1[0-9]|2[0-9])\d{2}\b",  # 1000-2999年的年份
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",  # 日期格式
            r"\b(?:\d{4}s|'?\d{2}s)\b"  # 年代格式
        ]
        for pattern in special_patterns:
            entities.update(re.findall(pattern, text))

        # 优化：避免重复添加年份
        year_matches = re.findall(r"\b(1[0-9]|2[0-9])\d{2}\b", text)
        for year in year_matches:
            entities.add(year)
            entities.add(f"{year}年")

        # 兜底逻辑简化
        if not entities:
            fallback_candidates = re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b", text)
            entities.update(fallback_candidates if fallback_candidates else text.split())

        return list(entities)

    def _extract_relations(self, text: str, entities: List[str]) -> List[Tuple[str, str, str]]:
        relations = []
        if len(entities) < 2:
            return relations

        # 优化：先筛选年份实体，减少循环内的正则匹配
        year_entities = [e for e in entities if re.match(r"\b(1[0-9]|2[0-9])\d{2}年?\b", e)]
        non_year_entities = [e for e in entities if e not in year_entities]

        # 年份相关关系
        for year_ent in year_entities:
            for other_ent in non_year_entities:
                relations.append((other_ent, "发生于", year_ent))
        # 非年份关系
        for i in range(len(non_year_entities)):
            for j in range(i + 1, len(non_year_entities)):
                relations.append((non_year_entities[i], "related_to", non_year_entities[j]))

        return relations

    def _add_entity(self, entity: str, doc_id: int):
        if entity not in self.graph:
            self.graph.add_node(entity)
            self.entity_to_docs[entity] = set()
        self.entity_to_docs[entity].add(doc_id)
        self.name_to_entity[entity.lower()] = entity

    def _add_relation(self, head: str, relation: str, tail: str):
        if head in self.graph and tail in self.graph:
            weight = 2.0 if relation == "is" else 1.0
            self.graph.add_edge(head, tail, label=relation, weight=weight)

    # 优化：批量获取嵌入（核心提速点）
    def _batch_get_text_embeddings(self, texts: List[str], batch_size=100) -> Dict[int, np.ndarray]:
        embeddings = []
        # 分批次请求（避免单次请求文本过多）
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.openai_client.embeddings.create(
                input=batch,
                model=self.api_config["model_name"]
            )
            embeddings.extend([np.array(item.embedding) for item in response.data])
        # 返回doc_id到嵌入的映射
        return {idx: emb for idx, emb in enumerate(embeddings)}

    # 优化：批量计算实体嵌入
    def _batch_compute_entity_embeddings(self, entities: List[str]):
        # 预处理实体文本（添加年份描述）
        input_texts = []
        entity_mapping = []  # 记录文本对应的实体
        for ent in entities:
            if re.match(r"\b(1[0-9]|2[0-9])\d{2}年?\b", ent):
                input_text = f"{ent} 年份" if ent.endswith('年') else f"{ent} year"
            else:
                input_text = ent
            input_texts.append(input_text)
            entity_mapping.append(ent)

        # 批量请求嵌入
        embeddings = self._batch_get_text_embeddings(input_texts)
        # 映射回实体
        for idx, ent in enumerate(entity_mapping):
            self.entity_embeddings[ent] = embeddings[idx]

    # 优化：用GPU计算BERT嵌入（备用：如果不想用外部API）
    def _get_bert_embedding(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, padding=True, max_length=512
        ).to(device)  # 移到GPU
        with torch.no_grad():  # 禁用梯度计算，提速+省显存
            outputs = self.encoder(**inputs)
        # 取CLS token的嵌入作为文本表示
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().squeeze()
        return embedding

    def _get_query_embedding(self, query: str) -> np.ndarray:
        # 批量计算单条查询的嵌入
        embeddings = self._batch_get_text_embeddings([query])
        return embeddings[0]

    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        query_entities = self._extract_entities(query)
        candidate_entities = self._get_similar_entities(query_entities, top_k=20)

        query_emb = self._get_query_embedding(query)

        # 优化：用向量化计算相似度（替代循环）
        entity_scores = {}
        if candidate_entities and query_emb is not None:
            for ent in candidate_entities:
                if ent in self.entity_embeddings:
                    # 归一化计算余弦相似度（GPU版可用torch计算）
                    ent_emb = self.entity_embeddings[ent]
                    sim = np.dot(query_emb, ent_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(ent_emb) + 1e-8)
                    entity_scores[ent] = sim

        subgraph = self.graph.subgraph(candidate_entities) if candidate_entities else nx.DiGraph()
        if len(subgraph) == 0:
            return []

        pagerank_scores = nx.pagerank(subgraph, weight='weight')

        alpha = 0.7
        final_scores = {
            ent: alpha * pagerank_scores[ent] + (1 - alpha) * entity_scores.get(ent, 0)
            for ent in pagerank_scores
        }

        sorted_entities = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        relevant_docs = self._get_docs_from_entities(sorted_entities[:k])

        # 年份查询过滤优化
        if re.match(r"\b(1[0-9]|2[0-9])\d{2}\b", query) and relevant_docs:
            filtered_docs = []
            for doc in relevant_docs:
                doc_id = doc["doc_id"]
                if doc_id in self.doc_embeddings:
                    doc_sim = np.dot(query_emb, self.doc_embeddings[doc_id]) / (
                        np.linalg.norm(query_emb) * np.linalg.norm(self.doc_embeddings[doc_id]) + 1e-8
                    )
                    if doc_sim > 0.3:
                        filtered_docs.append({**doc, "semantic_sim": round(doc_sim, 4)})
            if filtered_docs:
                return sorted(filtered_docs, key=lambda x: x["semantic_sim"], reverse=True)

        return relevant_docs

    def _get_similar_entities(self, query_entities: List[str], top_k: int) -> List[str]:
        matched = set()
        year_matched = set()

        for qe in query_entities:
            qe_lower = qe.lower()
            if qe_lower in self.name_to_entity:
                ent = self.name_to_entity[qe_lower]
                matched.add(ent)
                if re.match(r"\b(1[0-9]|2[0-9])\d{2}年?\b", ent):
                    year_matched.add(ent)

            if re.match(r"\b(1[0-9]|2[0-9])\d{2}\b", qe):
                year_matched.update([ent for ent in self.graph.nodes if qe in ent])

        if year_matched:
            return list(year_matched)
        if matched:
            return list(matched)

        fuzzy = {entity for qe in query_entities for entity in self.graph.nodes if qe.lower() in entity.lower()}
        return list(fuzzy)[:top_k]

    def _get_docs_from_entities(self, entities_scores: List[Tuple[str, float]]) -> List[Dict]:
        doc_scores = {}
        for entity, score in entities_scores:
            for doc_id in self.entity_to_docs.get(entity, set()):
                doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        return [{"doc_id": doc_id, "score": round(score, 4)} for doc_id, score in sorted_docs]


if __name__ == "__main__":
    start_total = time.time()
    hippo_rag = HippoRAG()
    prompt = input("输入文本路径：").strip()
    with open(prompt, "r", encoding="utf-8") as f:
        documents = json.load(f)
    print("构建知识图谱中...")
    hippo_rag.build_knowledge_graph(documents)
    print(f"\n总耗时: {time.time() - start_total:.2f} 秒")
    print(f"图谱包含 {len(hippo_rag.graph.nodes)} 个实体和 {len(hippo_rag.graph.edges)} 个关系")

    def preprocess(query):
        query = query.strip()
        candidates = [query, query.lower()]
        if '-' in query:
            candidates.append(query.replace('-', ' '))
        if re.search(r'\d[+\-*/]\d', query):
            spaced = re.sub(r'(\d)([+\-*/])(\d)', r'\1 \2 \3', query)
            candidates.append(spaced)
        if re.search(r'\b\d{4}s\b', query):
            decade_str = re.sub(r's\b', '', query)
            candidates.append(decade_str)
        decade_match = re.search(r"\b'?(\d{2})s\b", query)
        if decade_match:
            decade = decade_match.group(1)
            century = '19' if int(decade) > 30 else '20'
            candidates.append(f"{century}{decade}")
        year_match = re.search(r'\b(1[0-9]|2[0-9])\d{2}\b', query)
        if year_match:
            candidates.append(year_match.group())
            candidates.append(year_match.group()[2:])
        chinese_year_match = re.search(r'(\b(1[0-9]|2[0-9])\d{2})年\b', query)
        if chinese_year_match:
            candidates.append(chinese_year_match.group(1))

        return list(set(candidates))

    while True:
        print("\n输入查询内容")
        query = input(">").strip()
        if query in ["退出","exit","q","quit","滚吧你","滚吧"]:
            print("程序已退出！")
            break
        print()
        start_query = time.time()
        processed_queries = preprocess(query)
        results = []
        all_failed = True
        for processed in processed_queries:
            current_results = hippo_rag.retrieve(processed, k=2)
            if current_results:
                results.extend(current_results)
                # 去重
                seen_ids = set()
                unique_docs = []
                for res in results:
                    if res["doc_id"] not in seen_ids:
                        seen_ids.add(res["doc_id"])
                        unique_docs.append(res)
                # 排序
                if unique_docs and "semantic_sim" in unique_docs[0]:
                    unique_docs.sort(key=lambda x: x["semantic_sim"], reverse=True)
                else:
                    unique_docs.sort(key=lambda x: x["score"], reverse=True)
                results = unique_docs[:2]
                all_failed = False
                break

        if all_failed:
            print("数据库中无匹配结果")
        else:
            print("检索结果:")
            for result in results:
                doc_id = result["doc_id"]
                score = result["score"]
                sem_sim = result.get("semantic_sim", "N/A")
                print(f"文档ID: {doc_id}, 关联得分: {score:.4f}, 语义相似度: {sem_sim}")
                print(f"内容: {documents[doc_id]['text']}\n")
        print(f"查询耗时: {time.time() - start_query:.2f} 秒")
        print("-" * 80)