
import { Link } from "react-router-dom";
const projects = [
    {
        name: "Machine Learning Prediction",
        url: "/supervised-machine-learning"
    },
    {
        name: "NLP Text Classification",
        url: "/product-rag"
    },
    {
        name: "ML Document RAG",
        url: "/document-chatbot"
    },
    /*{
        name: "Customer Support System",
        url: "/customer-support"
    },
    {
        name: "FastAPI ML Application",
        url: "/fastapi-ml"
    },
    {
        name: "AI Job Search Assistant",
        url: "/ai-job-search"
    }*/
];
function Projects() {
  return (
    <section className="projects">
      <div className="section-heading">
        <h2>My Projects</h2>
        <p>Practical projects built using modern technologies.</p>
      </div>

      <div className="project-grid">
        {projects.map((project, index) => (
          <div className="project-card" key={index}>
            <div className="project-image">💻</div>
            <div className="project-content">
              <h3>{project.name}</h3>
              <p>Explore project architecture and implementation.</p>
              <Link to={project.url} className="project-link">
                View Project →
              </Link>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default Projects;
