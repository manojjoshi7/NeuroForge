
function Contact() {
  return (
    <section className="section">
      <div className="section-heading">
        <h2>Contact Us</h2>
        <p>Have a question? Get in touch.</p>
      </div>

      <form className="contact-form">

        <input
          type="text"
          placeholder="Your Name"
          required
        />

        <input
          type="email"
          placeholder="Your Email"
          required
        />

        <textarea
          placeholder="Your Message"
          rows="5"
          required
        />

        <button className="primary-btn" type="submit">
          Send Message
        </button>

      </form>
    </section>
  );
}

export default Contact;
