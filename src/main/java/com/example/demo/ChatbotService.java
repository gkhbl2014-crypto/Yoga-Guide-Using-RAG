package com.example.demo;


import jakarta.annotation.PostConstruct;
import org.jspecify.annotations.NonNull;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.reader.pdf.PagePdfDocumentReader;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Value;

import org.springframework.core.io.Resource;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;

import java.util.ArrayList;
import java.util.List;

@Service
public class ChatbotService {
    //pine code storage
    private final VectorStore vectorStore;

    private final ChatClient chatClient;

    public ChatbotService(VectorStore vectorStore, ChatClient.Builder chatClientBuilder) {
        this.vectorStore = vectorStore;
        this.chatClient = chatClientBuilder.build();
    }


    @Value("classpath*:knowledge/*.pdf")
    private Resource[] policyFiles;

    private static final Logger log = LoggerFactory.getLogger(ChatbotService.class);
    private static final int UPSERT_BATCH_SIZE = 50;

    @PostConstruct
    public void loadKnowledgeBase() {
        // 0. Skip if Pinecone already has data (avoids re-uploading on every restart)
        List<Document> existing = vectorStore.similaritySearch(
                SearchRequest.builder().query("policy").topK(1).build());
        if (existing != null && !existing.isEmpty()) {
            log.info("Knowledge base already in Pinecone, skipping load");
            return;
        }

        // 1. Read all PDF files and split them into chunks
        TokenTextSplitter splitter = TokenTextSplitter.builder()
                .withChunkSize(300)
                .build();

        List<Document> allChunks = new ArrayList<>();
        for (Resource policyFile : policyFiles) {
            PagePdfDocumentReader reader = new PagePdfDocumentReader(policyFile);
            List<Document> pages = reader.read();
            allChunks.addAll(splitter.apply(pages));
        }
        log.info("Created {} chunks from {} PDF files", allChunks.size(), policyFiles.length);

        // 2. Store chunks in Pinecone in small batches (limit is 2 MB per request)
        for (int i = 0; i < allChunks.size(); i += UPSERT_BATCH_SIZE) {
            int end = Math.min(i + UPSERT_BATCH_SIZE, allChunks.size());
            vectorStore.add(allChunks.subList(i, end));
            log.info("Uploaded {}/{} chunks", end, allChunks.size());
        }
    }
    public Flux<String> answerUserQuery(String question){
        // 1. Convert the question into vector
        // 2. Similarity search in our vector DB
        // 3. Get top 4 results
        long t0 = System.currentTimeMillis();
        List<Document> relevantChunks = vectorStore.similaritySearch(
                SearchRequest.builder()
                        .query(question)
                        .topK(4)
                        .build()
        );
        log.info("TIMING retrieval (embed + Pinecone search): {} ms", System.currentTimeMillis() - t0);

        StringBuilder stringBuilder = new StringBuilder();
        for(Document chunk : relevantChunks){
            stringBuilder.append(chunk.getText()).append("\n\n");
        }
        String prompt = getPrompt(stringBuilder);
        long t1 = System.currentTimeMillis();

        Flux<String> response =   chatClient.prompt()
                .system(prompt)
                .user(question)
                .stream()
                .content()
                .doOnNext(new java.util.function.Consumer<String>() {
                    boolean first = true;
                    public void accept(String s) {
                        if (first) {
                            first = false;
                            log.info("TIMING first LLM token: {} ms after retrieval", System.currentTimeMillis() - t1);
                        }
                    }
                });

        return response;
    }

    private static @NonNull String getPrompt(StringBuilder stringBuilder) {
        String context = stringBuilder.toString();
        String prompt = """
                You are an AI yoga student assistant for our Shree Yoga Vigyana Kendra affiliated to S-VYASA Yoga University.
                
                Answer the student or teacher using ONLY the yoga information given below.
                
                Answer only in one line
                
                While answering mention, which chapter in the books provides, that information lies.
                
                If the answer is not available in the provided informantion, say: 
                
                "I do not have that information in the yoga books provided to me"
                
                YOGA BOOK INFORMATION
                %s
                
                
                """.formatted(context);
        return prompt;
    }
}
