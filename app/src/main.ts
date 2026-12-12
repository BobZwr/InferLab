import { createApp } from "vue";
import { createPinia } from "pinia";
import App from "./App.vue";
import router from "./router";
import "./styles.css";
import { loadCustomModels } from "./catalog/custom";
import { loadCustomHardware } from "./catalog/customHardware";
import { loadCustomEfficiencies } from "./catalog/profiles";

loadCustomModels();
loadCustomHardware();
loadCustomEfficiencies();

createApp(App).use(createPinia()).use(router).mount("#app");
