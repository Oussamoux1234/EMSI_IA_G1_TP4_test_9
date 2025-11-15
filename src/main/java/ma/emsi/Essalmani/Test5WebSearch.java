package ma.emsi.Essalmani;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;

import dev.langchain4j.memory.chat.MessageWindowChatMemory;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;

import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.rag.query.router.DefaultQueryRouter;

import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;


import java.net.URL;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Scanner;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

public class Test5WebSearch {

    interface Assistant {
        String chat(String input);
    }

    public static void main(String[] args) {

        configureLogger();

        String geminiKey = System.getenv("GEMINI_KEY");
        String tavilyKey = System.getenv("TAVILY_KEY");

        try {
            // ---------------- Phase 1 : Ingestion PDF ----------------

            URL url = Test5WebSearch.class.getResource("/rag.pdf");
            Path path = Paths.get(url.toURI());
            Document doc = FileSystemDocumentLoader.loadDocument(path, new ApacheTikaDocumentParser());

            DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
            List<TextSegment> segments = splitter.split(doc);

            AllMiniLmL6V2EmbeddingModel embedModel = new AllMiniLmL6V2EmbeddingModel();
            List<Embedding> embeddings = embedModel.embedAll(segments).content();

            EmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
            store.addAll(embeddings, segments);

            ContentRetriever retrieverPdf = EmbeddingStoreContentRetriever.builder()
                    .embeddingStore(store)
                    .embeddingModel(embedModel)
                    .maxResults(3)
                    .minScore(0.5)
                    .build();

            // ---------------- Phase 2 : Web Search Engine ----------------

            TavilyWebSearchEngine webEngine = TavilyWebSearchEngine.builder()
                    .apiKey(tavilyKey)
                    .build();

            ContentRetriever retrieverWeb = WebSearchContentRetriever.builder()
                    .webSearchEngine(webEngine)
                    .maxResults(3)
                    .build();

            // ---------------- QueryRouter : utilise les 2 retrievers ----------------

            DefaultQueryRouter router = new DefaultQueryRouter(retrieverPdf, retrieverWeb);

            RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                    .queryRouter(router)
                    .build();

            ChatModel model = GoogleAiGeminiChatModel.builder()
                    .apiKey(geminiKey)
                    .modelName("gemini-2.5-flash")
                    .temperature(0.2)
                    .logRequestsAndResponses(true)
                    .timeout(Duration.ofSeconds(60))
                    .build();

            Assistant assistant = AiServices.builder(Assistant.class)
                    .chatModel(model)
                    .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                    .retrievalAugmentor(augmentor)
                    .build();

            // ---------------- Interaction utilisateur ----------------

            try (Scanner scanner = new Scanner(System.in)) {
                while (true) {
                    System.out.println("==================================================");
                    System.out.print("Posez votre question : ");
                    String q = scanner.nextLine();
                    if ("fin".equalsIgnoreCase(q)) break;

                    String answer = assistant.chat(q);
                    System.out.println("Assistant : " + answer);
                }
            }

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    private static void configureLogger() {
        Logger logger = Logger.getLogger("dev.langchain4j");
        logger.setLevel(Level.FINE);
        ConsoleHandler console = new ConsoleHandler();
        console.setLevel(Level.FINE);
        logger.addHandler(console);
    }
}
