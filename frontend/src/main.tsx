import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import './styles/workbench.css';

const rootContainer = document.getElementById('root');
if (!rootContainer) {
  throw new Error('Missing #root mount container in index.html');
}

createRoot(rootContainer).render(
  <StrictMode>
    <App />
  </StrictMode>
);
