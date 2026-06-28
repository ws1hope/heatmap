import { Link, NavLink, Route, Routes } from 'react-router-dom'
import OverviewPage from './pages/OverviewPage'
import SingleCamPage from './pages/SingleCamPage'

export default function App() {
  return (
    <div className="app">
      <header className="top-bar">
        <Link to="/" style={{ textDecoration: 'none', color: 'inherit' }}>
          <h1>🔥 Grad-CAM Studio</h1>
        </Link>
        <nav>
          <NavLink to="/" end className={({ isActive }) => (isActive ? 'active' : '')}>
            单方法
          </NavLink>
          <NavLink to="/overview" className={({ isActive }) => (isActive ? 'active' : '')}>
            AI-CAM 总览
          </NavLink>
        </nav>
      </header>
      <Routes>
        <Route path="/" element={<SingleCamPage />} />
        <Route path="/overview" element={<OverviewPage />} />
      </Routes>
    </div>
  )
}
