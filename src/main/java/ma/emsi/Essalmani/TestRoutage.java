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

import dev.langchain4j.rag.DefaultRetrievalAugmentor;


import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;

import dev.langchain4j.rag.RetrievalAugmentor;

import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;

import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.net.URL;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Scanner;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Test 3 - Routage
 * Utilise rag.pdf (support) et rse.pdf (autre sujet).
 * Conforme aux instructions TP (LangChain4j 1.5.0).
 */
public class TestRoutage {

    // Assistant interface (identique aux autres tests)
    interface Assistant {
        String chat(String userMessage);
    }

    public static void main(String[] args) {

        configureLogger(); // active logging pour voir le routage (Test 2 style)

        String llmKey = System.getenv("GEMINI_KEY");
        if (llmKey == null || llmKey.isEmpty()) {
            System.err.println("❌ GEMINI_KEY non défini.");
            return;
        }

        try {
            // Embedding model (commun aux deux stores)
            EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

            // Parser Tika
            ApacheTikaDocumentParser parser = new ApacheTikaDocumentParser();

            // ---------- PHASE 1 : INGESTION POUR 2 DOCUMENTS ----------
            // Document 1 : rag.pdf (support RAG)
            EmbeddingStore<TextSegment> storeRag = createEmbeddingStoreFromResource("/rag.pdf", parser, embeddingModel);

            // Document 2 : rse.pdf (autre sujet)
            EmbeddingStore<TextSegment> storeRse = createEmbeddingStoreFromResource("/rse.pdf", parser, embeddingModel);

            System.out.println("✅ Ingestion terminée pour les deux documents.");

            // ---------- PHASE 2 : CREATION DES RETRIEVERS ----------
            ContentRetriever retrieverRag = EmbeddingStoreContentRetriever.builder()
                    .embeddingStore(storeRag)
                    .embeddingModel(embeddingModel)
                    .maxResults(3)
                    .minScore(0.5)
                    .build();

            ContentRetriever retrieverRse = EmbeddingStoreContentRetriever.builder()
                    .embeddingStore(storeRse)
                    .embeddingModel(embeddingModel)
                    .maxResults(3)
                    .minScore(0.5)
                    .build();

            // ---------- CREATION DU ChatModel (utilisé pour le routage et l'assistant) ----------
            ChatModel chatModel = GoogleAiGeminiChatModel.builder()
                    .apiKey(llmKey)
                    .modelName("gemini-2.5-flash")
                    .temperature(0.2) // un peu bas pour le RAG
                    .timeout(Duration.ofSeconds(60))
                    .logRequestsAndResponses(true) // voir les échanges utilisés pour décider du route
                    .build();

            // ---------- CREATION DU QUERY ROUTER (LanguageModelQueryRouter) ----------
            // Map<ContentRetriever, String> : description en langage naturel des deux sources
            Map<ContentRetriever, String> descriptions = new HashMap<>();
            descriptions.put(retrieverRag, "Ce fichier contient le support de cours sur le RAG, fine-tuning et techniques de récupération d'information.");
            descriptions.put(retrieverRse, "Ce fichier contient des informations sur le RSE (Responsabilité Sociétale des Entreprises) — sujet non lié à l'IA.");

            QueryRouter queryRouter = new LanguageModelQueryRouter(chatModel, descriptions);

            // ---------- CREATION DU RetrievalAugmentor ----------
            RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                    .queryRouter(queryRouter)
                    .build();

            // ---------- CREATION DE L'ASSISTANT (avec retrievalAugmentor) ----------
            ChatMemory memory = MessageWindowChatMemory.withMaxMessages(10);

            Assistant assistant = AiServices.builder(Assistant.class)
                    .chatModel(chatModel)
                    .chatMemory(memory)
                    .retrievalAugmentor(retrievalAugmentor) // utilisation du routage
                    .build();

            // ---------- BOUCLE D'INTERACTION ----------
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

    /**
     * Charge un document depuis le classpath (resources) et crée un EmbeddingStore en mémoire.
     * @param resourcePath chemin dans resources, e.g. "/rag.pdf" (doit exister dans src/main/resources)
     * @param parser ApacheTikaDocumentParser instance
     * @param embeddingModel modèle d'embeddings (AllMiniLmL6V2)
     * @return EmbeddingStore<TextSegment> rempli
     * @throws Exception
     */
    private static EmbeddingStore<TextSegment> createEmbeddingStoreFromResource(String resourcePath,
                                                                                ApacheTikaDocumentParser parser,
                                                                                EmbeddingModel embeddingModel) throws Exception {
        URL url = TestRoutage.class.getResource(resourcePath);
        if (url == null) {
            throw new IllegalArgumentException("Ressource introuvable: " + resourcePath + ". Place le fichier dans src/main/resources/");
        }
        Path path = Paths.get(url.toURI());

        Document document = FileSystemDocumentLoader.loadDocument(path, parser);
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
        List<TextSegment> segments = splitter.split(document);

        System.out.println("Chargé " + resourcePath + " -> segments: " + segments.size());

        Response<List<Embedding>> response = embeddingModel.embedAll(segments);
        List<Embedding> embeddings = response.content();

        EmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
        store.addAll(embeddings, segments);

        return store;
    }

    // Active logging Java util pour voir les interactions (Test 2 style)
    private static void configureLogger() {
        Logger logger = Logger.getLogger("dev.langchain4j");
        logger.setLevel(Level.FINE);

        ConsoleHandler handler = new ConsoleHandler();
        handler.setLevel(Level.FINE);

        logger.addHandler(handler);
    }
}
