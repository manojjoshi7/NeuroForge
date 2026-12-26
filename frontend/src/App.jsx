import Header from "./components/Header";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Footer from "./components/Footer";
import Home from "./pages/Home";
import Courses from "./pages/Courses";
import Projects from "./pages/Projects";
import Technologies from "./pages/Technologies";
import About from "./pages/About";
import Contact from "./pages/Contact";
import SupervisedMachineLearning from "./pages/SupervisedMachineLearning";
import ProductRag from "./pages/ProductRag";
import DocumentChatbot from "./pages/DocumentChatbot";
import './styles/app.css';

function App(){
    return(
      <BrowserRouter>  
       <div className="app">

          <Header />
           
           <Routes>

             <Route path="/" element={<Home />} />
             <Route path="/courses" element={<Courses />} />
             <Route path="/projects" element={<Projects />} />
             <Route path="/technologies" element={<Technologies />} />
             <Route path="/about" element={<About />} />
             <Route path="/contact" element={<Contact />} />
             <Route path="/supervised-machine-learning" element={<SupervisedMachineLearning />} />
             <Route path="/product-rag" element={<ProductRag />} />
             <Route path="/document-chatbot" element={<DocumentChatbot />} />

             <Route path="*" element={
                    <div className="section">
                        <h2>404 - Page Not Found</h2>
                    </div>
              }
            />

           </Routes>
           

          <Footer />

          </div>
       </BrowserRouter>   

    )

}
export default App;