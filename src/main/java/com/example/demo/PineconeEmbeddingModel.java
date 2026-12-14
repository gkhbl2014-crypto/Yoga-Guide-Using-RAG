package com.example.demo;



import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.*;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Primary;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.util.*;

@Component
@Primary
public class PineconeEmbeddingModel implements EmbeddingModel {

    private static final String MODEL = "llama-text-embed-v2";
    private static final int DIMENSION = 1024;
    private static final int MAX_BATCH = 96;   // Pinecone's per-request limit

    private final RestClient client;

    public PineconeEmbeddingModel(@Value("${spring.ai.vectorstore.pinecone.api-key}") String apiKey) {
        this.client = RestClient.builder()
                .baseUrl("https://api.pinecone.io")
                .defaultHeader("Api-Key", apiKey)
                .defaultHeader("X-Pinecone-Api-Version", "2026-04")
                .build();
    }

    // Used when storing documents
    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
        return embedTexts(request.getInstructions(), "passage");
    }

    // Used when searching with a user question
    @Override
    public float[] embed(String text) {
        return embedTexts(List.of(text), "query").getResult().getOutput();
    }

    @Override
    public float[] embed(Document document) {
        return embedTexts(List.of(document.getText()), "passage").getResult().getOutput();
    }

    @Override
    public int dimensions() {
        return DIMENSION;
    }

    private EmbeddingResponse embedTexts(List<String> texts, String inputType) {
        List<Embedding> results = new ArrayList<>();
        for (int start = 0; start < texts.size(); start += MAX_BATCH) {
            List<String> batch = texts.subList(start, Math.min(start + MAX_BATCH, texts.size()));

            Map<String, Object> body = Map.of(
                    "model", MODEL,
                    "parameters", Map.of(
                            "input_type", inputType,
                            "truncate", "END",
                            "dimension", DIMENSION),
                    "inputs", batch.stream().map(t -> Map.of("text", t)).toList());

            PineconeEmbedResponse response = client.post()
                    .uri("/embed")
                    .body(body)
                    .retrieve()
                    .body(PineconeEmbedResponse.class);

            for (PineconeEmbedResponse.Item item : response.data()) {
                results.add(new Embedding(item.values(), results.size()));
            }
        }
        return new EmbeddingResponse(results);
    }

    record PineconeEmbedResponse(List<Item> data) {
        record Item(float[] values) {}
    }
}
