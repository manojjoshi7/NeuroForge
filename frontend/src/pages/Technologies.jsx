
function Technologies() {
  const technologies = [
    "Python",
    "JavaScript",
    "React JS",
    "Node.js",
    "FastAPI",
    "Django",
    "Machine Learning",
    "Deep Learning",
    "NLP",
    "LangChain",
    "PostgreSQL",
    "MySQL"
  ];

  return (
    <section className="technology">
      <div className="section-heading">
        <h2>Technology Stack</h2>
        <p>Tools and technologies I am learning.</p>
      </div>

      <div className="tech-grid">
        {technologies.map((tech, index) => (
          <div className="tech-card" key={index}>
            <div className="tech-icon">⚙️</div>
            <h3>{tech}</h3>
          </div>
        ))}
      </div>
    </section>
  );
}

export default Technologies;
