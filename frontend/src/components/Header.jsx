import { NavLink } from "react-router-dom";

function Header() {
  return (
    <header className="header">
      <div className="logo">
        <NavLink to="/">
           <h2>TechLearning</h2>
        </NavLink>
      </div>

      <nav className="navbar">
       <NavLink to="/" end>
          Home
       </NavLink>
        
        <NavLink to="/projects">
          Projects
        </NavLink>
        

         <NavLink to="/about">
          About
        </NavLink>
        
        
      </nav>

      
    </header>
  );
}
export default Header;