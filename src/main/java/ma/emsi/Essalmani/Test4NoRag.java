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
import dev.langchain4j.model.input.Prompt;
import dev.langchain4j.model.input.PromptTemplate;

import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;

import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.QueryRouter;

import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.net.URL;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.*;
import java.util.logging.*;

public class Test4NoRag {

    interface Assistant {
        String chat(String msg);
    }

    public static void main(String[] args) {

        configureLogger();

        String key = System.getenv("GEMINI_KEY");

        try {
            // Charger rag.pdf
            URL url = Test4NoRag.class.getResource("/rag.pdf");
            if (url == null) throw new IllegalArgumentException("Place rag.pdf dans src/main/resources/");
            Path path = Paths.get(url.toURI());

            Document doc = FileSystemDocumentLoader.loadDocument(path, new ApacheTikaDocumentParser());

            DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
            List<TextSegment> segments = splitter.split(doc);

            AllMiniLmL6V2EmbeddingModel embedModel = new AllMiniLmL6V2EmbeddingModel();
            List<Embedding> embeds = embedModel.embedAll(segments).content();

            EmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
            store.addAll(embeds, segments);

            ContentRetriever retriever = EmbeddingStoreContentRetriever.builder()
                    .embeddingStore(store)
                    .embeddingModel(embedModel)
                    .maxResults(3)
                    .minScore(0.5)
                    .build();

            ChatModel model = GoogleAiGeminiChatModel.builder()
                    .apiKey(key)
                    .modelName("gemini-2.5-flash")
                    .temperature(0.2)
                    .timeout(Duration.ofSeconds(60))
                    .logRequestsAndResponses(true)
                    .build();

            // ----------- QueryRouter personnalisé (version TP) -----------

            QueryRouter router = new QueryRouter() {

                PromptTemplate template = PromptTemplate.from(
                        "Est-ce que la requête suivante porte sur l'IA ? " +
                                "Réponds seulement par 'oui', 'non' ou 'peut-être'.\n" +
                                "Requête : {{question}}"
                );

                @Override
                public List<ContentRetriever> route(Query query) {

                    String question = query.text();
                    Prompt prompt = template.apply(Map.of("question", question));

                    // 👉 La méthode TP
                    String response = model.chat(String.valueOf(prompt));

                    System.out.println("🧭 Router LM a répondu : " + response);

                    if (response.toLowerCase().contains("non")) {
                        return Collections.emptyList(); // ❌ pas de RAG
                    }

                    return List.of(retriever); // ✔ utiliser RAG
                }
            };

            RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                    .queryRouter(router)
                    .build();

            Assistant assistant = AiServices.builder(Assistant.class)
                    .chatModel(model)
                    .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                    .retrievalAugmentor(augmentor)
                    .build();

            Scanner sc = new Scanner(System.in);

            while (true) {
                System.out.println("==================================================");
                System.out.print("Posez votre question : ");
                String q = sc.nextLine();

                if ("fin".equalsIgnoreCase(q)) break;

                String answer = assistant.chat(q);
                System.out.println("Assistant : " + answer);
            }

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    private static void configureLogger() {
        Logger logger = Logger.getLogger("dev.langchain4j");
        logger.setLevel(Level.FINE);
        ConsoleHandler h = new ConsoleHandler();
        h.setLevel(Level.FINE);
        logger.addHandler(h);
    }
}
