package ma.emsi.Essalmani;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;

import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;

import dev.langchain4j.model.output.Response;

import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;

import dev.langchain4j.service.AiServices;

import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Scanner;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

public class RagNaifLogger {

    public static void main(String[] args) {

        configureLogger(); // Activation logs LangChain4j

        String llmKey = System.getenv("GEMINI_KEY");
        if (llmKey == null || llmKey.isEmpty()) {
            System.err.println("❌ GEMINI_KEY non défini.");
            return;
        }

        try {
            // ---------------------------
            // PHASE 1 : Ingestion
            // ---------------------------
            System.out.println("📄 Chargement du PDF...");
            Path path = Path.of("src/main/resources/rag.pdf");

            ApacheTikaDocumentParser parser = new ApacheTikaDocumentParser();
            Document document = FileSystemDocumentLoader.loadDocument(path, parser);

            DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
            List<TextSegment> segments = splitter.split(document);
            System.out.println("📌 Segments générés : " + segments.size());

            EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

            Response<List<Embedding>> resp = embeddingModel.embedAll(segments);
            List<Embedding> embeddings = resp.content();

            EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
            embeddingStore.addAll(embeddings, segments);

            // ---------------------------
            // PHASE 2 : Assistant RAG
            // ---------------------------
            ChatModel chatModel = GoogleAiGeminiChatModel.builder()
                    .apiKey(llmKey)
                    .modelName("gemini-2.5-flash")
                    .temperature(0.3)
                    .timeout(Duration.ofSeconds(60))
                    .logRequestsAndResponses(true)   // <-- Test 2 requirement
                    .build();

            ContentRetriever retriever = EmbeddingStoreContentRetriever.builder()
                    .embeddingStore(embeddingStore)
                    .embeddingModel(embeddingModel)
                    .maxResults(2)
                    .minScore(0.5)
                    .build();

            ChatMemory memory = MessageWindowChatMemory.withMaxMessages(10);

            Assistant assistant = AiServices.builder(Assistant.class)
                    .chatModel(chatModel)
                    .chatMemory(memory)
                    .contentRetriever(retriever)
                    .build();

            // ---------------------------
            // BOUCLE DE DIALOGUE (version requise)
            // ---------------------------
            try (Scanner scanner = new Scanner(System.in)) {
                while (true) {
                    System.out.println("==================================================");
                    System.out.println("Posez votre question : ");
                    String question = scanner.nextLine();
                    if (question.isBlank()) {
                        continue;
                    }
                    System.out.println("==================================================");
                    if ("fin".equalsIgnoreCase(question)) {
                        break;
                    }
                    String reponse = assistant.chat(question);
                    System.out.println("Assistant : " + reponse);
                    System.out.println("==================================================");
                }
            }

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    // ---------------------------
    // LOGGING POUR TEST 2
    // ---------------------------
    private static void configureLogger() {
        Logger logger = Logger.getLogger("dev.langchain4j");
        logger.setLevel(Level.FINE);

        ConsoleHandler handler = new ConsoleHandler();
        handler.setLevel(Level.FINE);

        logger.addHandler(handler);
    }
}
