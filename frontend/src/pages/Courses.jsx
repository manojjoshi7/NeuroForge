
function Courses() {
  const courses = [
    "Python Programming",
    "Supervised Machine Learning",
    "Unsupervised Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Retrieval Augmented Generation",
    "FastAPI Development",
    "React JS",
    "Node.js"
  ];

  return (
    <section className="courses">
      <div className="section-heading">
        <h2>My Learning Courses</h2>
        <p>Explore programming and AI technologies.</p>
      </div>

      <div className="course-grid">
        {courses.map((course, index) => (
          <div className="course-card" key={index}>
            <div className="course-icon">🚀</div>
            <h3>{course}</h3>
            <p>Learn concepts with practical examples and projects.</p>
            <a href="#learn">Learn More →</a>
          </div>
        ))}
      </div>
    </section>
  );
}

export default Courses;
