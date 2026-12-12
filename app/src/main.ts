import { createApp } from "vue";
import { createPinia } from "pinia";
import App from "./App.vue";
import router from "./router";
import "./styles.css";
import { loadCustomModels } from "./catalog/custom";
import { loadCustomEfficiencies } from "./catalog/profiles";

loadCustomModels();
loadCustomEfficiencies();

createApp(App).use(createPinia()).use(router).mount("#app");
