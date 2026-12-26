import '../styles/doc-chatbot.css';
import { API_BASE_URL } from "../config/api";

/*
1 - useState एक Hook है जिसका उपयोग  Component के अंदर Data को Store और Update करने के लिए किया जाता है।
    Example:
    useState का Syntax
    const [state, setState] = useState(initialValue);
    useState     <=====>	React Hook
    state        <=====>	Current Value
    setState     <=====>	Value Update करने वाला Function
    initialValue <=====>	शुरुआत की Value
    जब state update होती है तो React component को दोबारा render करता है।

2- React में useRef एक Hook है, जिसका उपयोग किसी वैल्यू को स्टोर करने या HTML element को सीधे access करने के लिए किया जाता है।

        आसान भाषा में: useRef का उपयोग ऐसी जानकारी को याद रखने के लिए होता है जिसे बदलने पर React component दोबारा render नहीं होना चाहिए।

        useRef क्यों इस्तेमाल करते हैं?
        इसके मुख्य तीन उपयोग हैं:
        1. HTML elements को access करना।
        2. बिना component को re-render किए किसी value को store करना।
        3. Timer, previous value और DOM elements को reference करना।

*************************************************        
useState और useRef में अंतर        
==========================================================================s        

Feature	                   |    useState	    |   useRef
Value Store	               |     Yes	        |    Yes
Value Change पर Re-render  |	 Yes	        |     No
UI Update	               |     Yes	        |    No automatic update
DOM Access	               |   Directly नहीं	  |   Yes
Main Purpose	           | UI State Manage    |	Reference Store
==========================================================================
*/
import { useState, useRef,useEffect } from "react";

function DocumentChatbot() {
    
    const [files, setFiles] = useState([]);
    const [messages, setMessages] = useState([
        {
            role: "assistant",
            text: "Hello! Welcome to NeuroForge AI. Upload a document and ask me any question about its content."
        }
    ]);
    const [question, setQuestion] = useState("");
    const [loading, setLoading] = useState(false);

    const fileInput = useRef(null);

    const [chunkWords, setChunkWords] = useState(120);
    const [overlap, setOverlap] = useState(20);
    
    const [sources, setSources] = useState({});
    const [totalChunks, setTotalChunks] = useState(0);
    const [sourcesLoading, setSourcesLoading] = useState(true);
     const getSources = async () => {

        try {

            const response = await fetch(
                `${API_BASE_URL}/api/sources`
            );

            if (!response.ok) {
                throw new Error("Unable to fetch sources");
            }

            const data = await response.json();
            
            setSources(data.sources);
            setTotalChunks(data.total_chunks);

        } catch (error) {

            console.error("Sources API Error:", error);

        } finally {

            setSourcesLoading(false);

        }
    };
    useEffect(() => {
      getSources();

    }, []);
    // Document selection
    const handleFileChange = (e) => {
        
        const selectedFiles = Array.from(e.target.files);
        setFiles(selectedFiles);
        
    };
    const uploadDocument = async () => {

    if (files.length === 0) return;

    const formData = new FormData();

    // Append multiple files
    files.forEach((file) => {
        formData.append("files", file);
    });

    // Chunk settings
    formData.append("chunk_words", chunkWords);
    formData.append("overlap", overlap);

    try {

        setLoading(true);

        const response = await fetch(
            `${API_BASE_URL}/api/documents`,
            {
                method: "POST",
                body: formData
            }
        );

        if (!response.ok) {
            throw new Error("Document upload failed");
        }

        const data = await response.json();

        setMessages(prev => [
            ...prev,
            {
                role: "assistant",
                text: `Successfully uploaded documents.
                Chunk Size: ${chunkWords}
                Overlap: ${overlap}`
            }
        ]);

        // Refresh Knowledge Base
        await getSources();

        // Clear selected files
        setFiles([]);
        fileInput.current.value = "";

    } catch (error) {

        alert(error.message);

    } finally {

        setLoading(false);

    }

};
    const sendMessage = async () => {

        if (!question.trim() || loading) return;
        const userQuestion = question;
        /*
        ...prev को Spread Operator कहते हैं। इसका उपयोग किसी Array या Object की पुरानी values को copy करके उसमें नई values add या update करने के लिए किया जाता है।
        */
        setMessages(prev => [
            ...prev,
            {
                role: "user",
                text: userQuestion
            }
        ]);
        setQuestion("");
        setLoading(true);

        try {

           const response = await fetch(
                `${API_BASE_URL}/api/chat`,
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({
                        question: userQuestion,
                        document_id: file?.name || null
                    })
                }
            );
             if (!response.ok) {
                throw new Error("Unable to get answer");
            }

             const data = await response.json();

             setMessages(prev => [
                ...prev,
                {
                    role: "assistant",
                    text: data.answer || "No answer received."
                }
            ]);

        }catch(error){

            setMessages(prev => [
                ...prev,
                {
                    role: "assistant",
                    text: "Unable to connect with the AI server. Please check your backend."
                }
            ]);




        }
        finally {
            setLoading(false);
        }


    };
    // Clear conversation
    const clearChat = () => {
        setMessages([
            {
                role: "assistant",
                text: "Hello! Upload a document and ask me anything."
            }
        ]);
    };


    return (

        <div className="chatbot-page">

            {/* Sidebar */}

            <aside className="chat-sidebar">

                <div className="sidebar-title">
                    <h2>NeuroForge AI</h2>
                    <p>Document Assistant</p>
                </div>

                <button
                    className="new-chat-btn"
                    onClick={clearChat}
                >
                    + New Conversation
                </button>

                <div className="upload-section">

                    <h3>Knowledge Base</h3>

                    <div
                        className="upload-box"
                        onClick={() => fileInput.current.click()}
                    >
                        <span>☁️</span>
                        <h4>Upload Document</h4>
                        <p>PDF, DOCX, TXT, CSV</p>
                    </div>

                    <input
                        type = "file"
                        ref  = {fileInput}
                        hidden
                        multiple
                        accept = ".pdf,.docx,.txt,.csv"
                        onChange = {handleFileChange}
                    />
                    {
                    files.length > 0 && (

                    <div className="uploaded-file">

                        <h4>Selected Documents ({files.length})</h4>

                        {files.map((file, index) => (

                            <div className="selected-file" key={index}>

                                <span>📄 {file.name}</span>

                            </div>

                        ))}

                        <button
                            onClick={uploadDocument}
                            disabled={loading}
                        >
                            {loading ? "Uploading..." : "Upload All"}
                        </button>

                    </div>
                 )}

                   {/* Chunk Settings */}

                    <div className="chunk-settings">

                        <h3>Chunk Settings</h3>

                        {/* Chunk Size Slider */}
                        <div className="slider-group">

                            <label>
                                Chunk Size (words)
                                <strong>{chunkWords}</strong>
                            </label>

                            <input
                                type="range"
                                min="50"
                                max="300"
                                step="10"
                                value={chunkWords}
                                onChange={(e) => setChunkWords(Number(e.target.value))}
                            />

                            <div className="slider-range">
                                <span>50</span>
                                <span>300</span>
                            </div>

                        </div>

                        {/* Chunk Overlap Slider */}
                        <div className="slider-group">

                            <label>
                                Chunk Overlap (words)
                                <strong>{overlap}</strong>
                            </label>

                            <input
                                type="range"
                                min="0"
                                max="60"
                                step="5"
                                value={overlap}
                                onChange={(e) => setOverlap(Number(e.target.value))}
                            />

                            <div className="slider-range">
                                <span>0</span>
                                <span>60</span>
                            </div>

                        </div>

                    </div>




                </div>
                
                <div className="knowledge-sources">

                    <h3>Knowledge Base</h3>

                    {sourcesLoading ? (

                        <p>Loading sources...</p>

                    ) : (

                        <>

                            <p>Total Chunks: {totalChunks}</p>

                            {Object.keys(sources).length > 0 ? (

                                Object.entries(sources).map(([filename, chunks]) => (

                                    <div key={filename} className="source-item">

                                        <span>📄 {filename}</span>

                                        <span>{chunks}</span>

                                    </div>

                                ))

                            ) : (

                                <p>No documents uploaded yet.</p>

                            )}

                        </>

                    )}

                </div>
                <div className="sidebar-bottom">
                    <p>Powered by NeuroForge AI</p>
                </div>

            </aside>

            {/* Main Chat Area */}

            <main className="chat-main">

                <div className="chat-header">

                    <div>
                        <h2>Document Chatbot</h2>
                        <p>Ask questions from your documents</p>
                    </div>

                    <button
                        className="clear-btn"
                        onClick={clearChat}
                    >
                        Clear Chat
                    </button>

                </div>

                {/* Messages */}

                <div className="chat-messages">

                  {
                     /*
                     Ternary Operator (if-else)
                     like:
                      message.role === "user" 
                      ? <div>User Message</div>
                      : <div>AI Message</div>

                      Logical AND (&&) – Only if condition
                      Like:
                       {isLoggedIn && <h2>Welcome User</h2>}
                    */
                    messages.map((message,index)=>(
                    <div key={index} className={`message ${message.role}`}>
                            <div className="avatar">
                                { message.role === 'user' ? "👤" : "🤖" }
                            </div>
                            <div className="message-content">
                                <h4>
                                  
                                    { message.role === "user"
                                        ? "You"
                                        : "NeuroForge AI"
                                    }
                                </h4>

                                <p>{message.text}</p>
                            </div>

                    </div>
                    ))
                  }
                  
                 {
                    loading && (
                        <div className="typing">
                            AI is processing your request...
                        </div>
                    )
                 }
                </div>

                {/* Chat Input */}

                <div className="chat-input-area">

                    <div className="chat-input">

                        <input
                            type="text"
                            placeholder="Ask anything about your document..."
                            value={question}
                            onChange={
                                (e)=>setQuestion(e.target.value)
                               }
                            onKeyDown={
                                (e) => {
                                    if(e.key==='Enter'){
                                      sendMessage();
                                    }
                                }

                            }   

                        />

                        <button onClick={sendMessage} disabled={loading}>
                            ➤
                        </button>

                    </div>

                    <p>
                        AI can make mistakes. Verify important information.
                    </p>

                </div>

            </main>

        </div>
    );
}

export default DocumentChatbot;
