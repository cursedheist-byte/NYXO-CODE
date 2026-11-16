import { HashRouter, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import Overview from "./pages/Overview";
import Repositories from "./pages/Repositories";
import DataProcessing from "./pages/DataProcessing";
import Datasets from "./pages/Datasets";
import Tokenizer from "./pages/Tokenizer";
import Training from "./pages/Training";
import Evaluation from "./pages/Evaluation";
import Checkpoints from "./pages/Checkpoints";
import Logs from "./pages/Logs";
import Settings from "./pages/Settings";

export default function App() {
  return (
    <HashRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/repositories" element={<Repositories />} />
          <Route path="/processing" element={<DataProcessing />} />
          <Route path="/datasets" element={<Datasets />} />
          <Route path="/tokenizer" element={<Tokenizer />} />
          <Route path="/training" element={<Training />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/checkpoints" element={<Checkpoints />} />
          <Route path="/logs" element={<Logs />} />
          <Route path="/settings" element={<Settings />} />
        </Routes>
      </Layout>
    </HashRouter>
  );
}
