// ============================================================
// Rapport technique : système IoT de surveillance des gaz
// NB : les images doivent être placées dans le dossier "images/"
//   images/esp32.jpg, images/mq2.jpg, images/mq7.jpg, images/mq135.jpg
// (Typst ne peut pas charger d'images depuis une URL.)
// ============================================================

#set document(
  title: "Conception et implémentation d'un système IoT de surveillance et de détection des gaz",
  author: "Mesbahi Mohamed Abedullah",
)

#set page(
  paper: "a4",
  margin: (top: 2.3cm, bottom: 2.3cm, left: 2.5cm, right: 2.5cm),
)

#set text(font: "New Computer Modern", size: 11pt, lang: "fr")
#set par(justify: true, leading: 0.7em, spacing: 1.1em)
#set heading(numbering: "1.1")
#show heading: it => block(above: 1.4em, below: 0.9em, it)
#show figure.caption: set text(size: 9.5pt, style: "italic")
#show raw.where(block: true): set block(
  fill: luma(245), inset: 8pt, radius: 3pt, width: 100%,
)

// ---------------- Page de garde ----------------
#align(center)[
  #text(size: 15pt, weight: "bold")[UNIVERSITÉ M'HAMED BOUGARA DE BOUMERDÈS]

  #v(0.3cm)
  #text(size: 13pt)[Département Informatique]

  #v(2cm)
  #text(size: 21pt, weight: "bold")[RAPPORT TECHNIQUE]

  #v(0.5cm)
  #text(size: 17pt, weight: "bold")[
    Conception et implémentation d'un système IoT de surveillance et de détection des gaz
  ]

  #v(1.5cm)
  #line(length: 75%)
  #v(1cm)

  *Réalisé par :* Mesbahi Mohamed Abedullah

  *Formation :* Master Intelligence Artificielle Appliquée

  #v(1cm)
  *Année universitaire : 2026–2027*

  #v(1.5cm)
  #line(length: 75%)
]

#pagebreak()

// Numérotation des pages à partir du sommaire
#set page(numbering: "1")
#counter(page).update(1)

#outline(title: "Sommaire", depth: 3)

#pagebreak()

// ---------------- Résumé ----------------
#heading(numbering: none)[Résumé]

L'Internet des objets (IoT) permet de connecter des capteurs, des systèmes embarqués et des applications afin de collecter, transmettre et exploiter des données en temps réel. Dans le domaine de la surveillance de l'environnement, cette technologie peut être utilisée pour suivre la présence de certains gaz et détecter des situations nécessitant une attention particulière.

Ce rapport présente la conception d'un système IoT de surveillance et de détection des gaz basé sur une carte ESP32 et trois capteurs de la famille MQ : MQ-2, MQ-7 et MQ-135. Chaque capteur possède une sensibilité différente et contribue à la surveillance de plusieurs paramètres liés à la qualité de l'air et à la présence de gaz.

Les données acquises sont destinées à être transmises par le protocole MQTT vers un broker distant HiveMQ. Un programme Python joue ensuite le rôle de relais entre ce broker et un broker Mosquitto exécuté dans Docker. Enfin, une application développée avec Streamlit permet de visualiser les données reçues.

Une étude bibliographique de quatre travaux scientifiques permet de comparer cette architecture avec des systèmes IoT similaires utilisant des capteurs MQ, des cartes ESP32 et des plateformes de communication.

*Mots-clés :* IoT, ESP32, MQ-2, MQ-7, MQ-135, MQTT, HiveMQ, Mosquitto, Python, Streamlit, détection de gaz.

#pagebreak()

// ---------------- 1. Introduction ----------------
= Introduction générale

La surveillance de la qualité de l'air et la détection de certains gaz constituent des applications importantes des systèmes embarqués et de l'Internet des objets. Dans différents environnements, la présence de gaz combustibles, de fumée ou de monoxyde de carbone peut représenter un risque pour les personnes et les installations.

Les systèmes traditionnels de surveillance peuvent présenter certaines limites, notamment en matière de collecte à distance, de centralisation des informations et de visualisation continue des mesures.

L'Internet des objets offre une solution permettant de connecter des capteurs à une plateforme informatique. Les mesures peuvent ainsi être acquises par un microcontrôleur, transmises à travers un réseau et affichées sur une interface de supervision.

Dans ce contexte, notre travail consiste à concevoir un système de surveillance basé sur une carte ESP32 et plusieurs capteurs de gaz de la famille MQ. Les données sont communiquées à l'aide du protocole MQTT, puis exploitées par une application Python.

== Problématique

Comment concevoir un système IoT capable de collecter les mesures provenant de plusieurs capteurs de gaz, de transmettre ces informations à travers MQTT et de les visualiser sur une interface de supervision ?

== Objectifs

Les principaux objectifs de ce travail sont :

- Étudier les caractéristiques des capteurs MQ-2, MQ-7 et MQ-135.
- Utiliser une carte ESP32 pour l'acquisition des données.
- Mettre en place une communication basée sur le protocole MQTT.
- Utiliser HiveMQ comme broker MQTT distant.
- Développer un programme Python pour transférer les messages vers Mosquitto.
- Exécuter Mosquitto dans un environnement Docker.
- Développer une interface de visualisation avec Streamlit.
- Étudier des travaux scientifiques similaires afin de situer notre approche.

// ---------------- 2. Composants ----------------
= Étude des composants et technologies

== Architecture générale du système

Le système repose sur plusieurs composants matériels et logiciels qui assurent l'acquisition, la transmission et la visualisation des données.

#figure(
  box(
    width: 90%,
    stroke: 1pt + gray,
    radius: 5pt,
    inset: 12pt,
  )[
    #align(center)[
      *Capteurs de gaz* \
      MQ-2 · MQ-7 · MQ-135 \
      #text(size: 17pt)[↓] \
      *Carte ESP32* \
      Acquisition et traitement des mesures \
      #text(size: 17pt)[↓] \
      *Wi-Fi et MQTT* \
      #text(size: 17pt)[↓] \
      *Broker HiveMQ* \
      #text(size: 17pt)[↓] \
      *Relais Python* \
      #text(size: 17pt)[↓] \
      *Mosquitto dans Docker* \
      #text(size: 17pt)[↓] \
      *Application Streamlit* \
      Visualisation des données
    ]
  ],
  caption: [Architecture générale du système],
)

Cette architecture sépare les différentes fonctions du système. L'ESP32 assure l'acquisition des données, MQTT assure leur transmission, Python réalise le transfert entre les deux brokers et Streamlit présente les informations à l'utilisateur.

== Carte ESP32

#figure(
  image("images/esp32.jpg", width: 55%),
  caption: [Carte ESP32 DevKitC],
)

L'ESP32 est un microcontrôleur intégrant des fonctionnalités Wi-Fi et Bluetooth. Il est adapté aux projets IoT puisqu'il permet de connecter différents capteurs et de transmettre leurs mesures vers des services distants.

Dans notre système, l'ESP32 assure principalement :

- La lecture des valeurs fournies par les capteurs.
- Le traitement initial des mesures.
- La connexion au réseau Wi-Fi.
- La publication des données vers le broker MQTT.

== Capteurs de gaz utilisés

Le système prévoit l'utilisation de trois capteurs de la famille MQ. Ces capteurs reposent sur une technologie de détection de gaz par variation de la résistance d'un matériau sensible.

=== Capteur MQ-2

#figure(
  image("images/mq2.jpg", width: 35%),
  caption: [Capteur MQ-2],
)

Le MQ-2 est un capteur utilisé pour détecter plusieurs gaz combustibles et la fumée. Il présente une sensibilité à différents gaz, notamment le GPL, le propane, le butane et le méthane.

Dans notre système, le MQ-2 contribue à la surveillance de la présence de gaz combustibles et de fumée.

=== Capteur MQ-7

#figure(
  image("images/mq7.jpg", width: 35%),
  caption: [Capteur MQ-7],
)

Le MQ-7 est principalement destiné à la détection du monoxyde de carbone (CO).

Il utilise un cycle de chauffage spécifique pour obtenir des mesures adaptées à son fonctionnement. Ce fonctionnement doit être pris en compte lors de la conception du programme d'acquisition.

Dans notre système, le MQ-7 est destiné à surveiller la présence de monoxyde de carbone.

=== Capteur MQ-135

#figure(
  image("images/mq135.jpg", width: 35%),
  caption: [Capteur MQ-135],
)

Le MQ-135 est un capteur utilisé pour la surveillance générale de la qualité de l'air. Il présente une sensibilité à plusieurs composés et gaz, notamment l'ammoniac, certaines vapeurs organiques et la fumée.

Il ne permet pas, à lui seul, d'identifier précisément un gaz particulier. Une calibration et une méthode de traitement adaptées sont nécessaires pour interpréter ses mesures.

Dans notre système, le MQ-135 complète les deux autres capteurs en apportant une information supplémentaire concernant la qualité de l'air.

=== Comparaison des trois capteurs

#figure(
  table(
    columns: (1fr, 2fr, 2fr),
    inset: 7pt,
    stroke: 0.5pt,
    fill: (_, row) => if row == 0 { luma(230) },
    [*Capteur*], [*Fonction principale*], [*Utilisation dans le projet*],
    [MQ-2], [Gaz combustibles et fumée], [Surveillance des gaz combustibles],
    [MQ-7], [Monoxyde de carbone (CO)], [Surveillance du CO],
    [MQ-135], [Qualité générale de l'air et plusieurs composés], [Surveillance complémentaire de l'air],
  ),
  caption: [Comparaison des capteurs MQ utilisés],
)

Les capteurs MQ fournissent généralement des valeurs électriques analogiques. Ces valeurs ne correspondent pas directement à une concentration exacte en ppm. Une calibration individuelle et une interprétation basée sur les caractéristiques techniques du capteur sont nécessaires avant de présenter des concentrations.

== Protocole MQTT

MQTT (Message Queuing Telemetry Transport) est un protocole de communication léger conçu pour les échanges de messages entre appareils connectés.

Il repose sur un modèle Publish/Subscribe :

- Publisher : appareil qui publie les données.
- Broker : serveur qui reçoit et distribue les messages.
- Subscriber : client qui s'abonne à un sujet pour recevoir les messages.

Dans notre architecture, l'ESP32 joue le rôle de Publisher. Le broker HiveMQ reçoit les messages et le programme Python les récupère pour les transférer vers Mosquitto.

== HiveMQ

HiveMQ fournit un broker MQTT permettant aux appareils IoT de communiquer à travers Internet.

Dans notre projet, le broker public HiveMQ est utilisé pour recevoir les messages publiés par l'ESP32.

Paramètres de connexion utilisés dans le prototype :

- Adresse : `broker.hivemq.com`
- Port : 1883
- Protocole : MQTT
- Réseau : Wi-Fi

L'utilisation d'un broker public facilite les essais de communication à distance. Toutefois, un environnement public ne doit pas être utilisé pour transmettre des informations sensibles.

== Mosquitto et Docker

Eclipse Mosquitto est un broker MQTT open source. Il permet de recevoir et de distribuer des messages MQTT aux clients connectés.

Dans notre projet, Mosquitto est exécuté dans un conteneur Docker. Cette approche facilite l'installation et l'exécution du broker dans un environnement isolé.

Le conteneur utilisé est nommé `mosquitto-iot`. Le port local 1884 est redirigé vers le port 1883 du conteneur.

== Python et Streamlit

Python est utilisé pour développer le programme de relais entre HiveMQ et Mosquitto.

Streamlit est un framework Python permettant de créer des interfaces web interactives. Il est utilisé pour développer un tableau de bord de supervision.

Le tableau de bord a pour objectif d'afficher les mesures reçues, de suivre leur évolution et de faciliter l'interprétation des informations.

// ---------------- 3. Conception ----------------
= Conception et implémentation du système

== Principe de fonctionnement

Le fonctionnement général du système est organisé en plusieurs étapes.

+ Les capteurs mesurent les paramètres liés à la présence de gaz et à la qualité de l'air.
+ L'ESP32 acquiert les valeurs analogiques.
+ Les mesures sont organisées dans un message structuré.
+ L'ESP32 publie le message vers HiveMQ à travers MQTT.
+ Le programme Python reçoit le message depuis HiveMQ.
+ Le programme Python republie le message vers Mosquitto.
+ L'application Streamlit récupère les informations depuis Mosquitto.
+ Les données sont affichées sur le tableau de bord.

== Acquisition des données

La phase d'acquisition consiste à récupérer les valeurs fournies par les capteurs connectés à l'ESP32.

Chaque capteur possède une sortie analogique qui peut être connectée à une entrée ADC de l'ESP32, en respectant les limites électriques et les recommandations des fabricants.

Les valeurs acquises peuvent être représentées par les variables suivantes :

- `mq2_value` : valeur analogique du MQ-2.
- `mq7_value` : valeur analogique du MQ-7.
- `mq135_value` : valeur analogique du MQ-135.

Ces valeurs constituent les données initiales du système. Leur conversion en concentrations de gaz nécessite une calibration spécifique.

== Structuration des messages

Pour faciliter l'échange des données, un format JSON peut être utilisé.

Exemple de structure de message :

```json
{
  "mq2": 420,
  "mq7": 315,
  "mq135": 510
}
```

Cet exemple représente des valeurs analogiques illustratives et non des concentrations réelles en ppm.

L'utilisation du format JSON permet de structurer les informations et de faciliter leur traitement dans Python.

== Publication MQTT depuis l'ESP32

Après l'acquisition des mesures, l'ESP32 établit une connexion Wi-Fi puis une connexion au broker HiveMQ.

Une fois la connexion établie, il publie les valeurs sur un topic MQTT.

Un topic possible pour le projet est :

```text
momohi/iot/gas
```

Les données peuvent ensuite être reçues par les clients abonnés à ce topic.

== Relais Python

Le programme Python assure la communication entre le broker distant HiveMQ et le broker local Mosquitto.

Cette étape est importante dans notre architecture car elle permet de transférer les messages reçus depuis Internet vers l'environnement local.

Le relais utilise la bibliothèque `paho-mqtt` pour gérer les connexions et les échanges MQTT.

Son fonctionnement général est le suivant :

- Établir une connexion avec HiveMQ.
- S'abonner au topic utilisé par l'ESP32.
- Recevoir les messages publiés.
- Établir une connexion avec Mosquitto.
- Republier les messages reçus sur le topic local correspondant.

Cette organisation permet de séparer la communication distante et la communication locale.

== Broker Mosquitto dans Docker

Le broker Mosquitto est exécuté dans un conteneur Docker nommé `mosquitto-iot`.

La configuration utilisée dans le prototype permet d'accéder au broker local à travers :

```text
127.0.0.1:1884
```

Le port 1884 de la machine hôte est associé au port 1883 du conteneur.

Les applications locales peuvent ainsi se connecter à Mosquitto pour recevoir les messages transférés par le relais Python.

== Tableau de bord Streamlit

L'application Streamlit représente la dernière étape de la chaîne de traitement.

Elle permet de présenter les données reçues depuis Mosquitto sous une forme compréhensible.

Les fonctionnalités envisagées sont :

- Affichage de la dernière valeur de chaque capteur.
- Visualisation de l'évolution des mesures.
- Présentation de l'état de réception des données.
- Affichage d'indicateurs permettant de signaler des valeurs nécessitant une vérification.

Les seuils d'alerte doivent être déterminés à partir de références techniques et de mesures calibrées. Les valeurs brutes des capteurs ne doivent pas être interprétées directement comme des concentrations exactes.

// ---------------- 4. Bibliographie ----------------
= Étude bibliographique

Cette partie présente quatre travaux scientifiques en relation avec la surveillance de l'air et la détection de gaz à l'aide de capteurs MQ et de technologies IoT.

== Article 1 : Smart Air Monitoring with IoT-based MQ Sensors using NodeMCU ESP32

Easterline et ses collaborateurs ont présenté en 2024 un système de surveillance de l'air utilisant plusieurs capteurs de la famille MQ associés à une carte NodeMCU ESP32 [1].

Le travail utilise notamment les capteurs MQ-2, MQ-7, MQ-8 et MQ-135. L'objectif est de collecter plusieurs informations concernant la qualité de l'air et de transmettre les mesures vers une plateforme permettant leur consultation.

Ce travail est particulièrement proche de notre projet puisque les trois capteurs MQ-2, MQ-7 et MQ-135 sont également utilisés dans notre conception.

La principale relation entre les deux travaux concerne l'utilisation d'une architecture multi-capteurs connectée à un microcontrôleur ESP32.

Notre projet reprend cette approche d'acquisition, mais met l'accent sur la chaîne de communication MQTT avec HiveMQ, un relais Python, Mosquitto et une interface Streamlit.

== Article 2 : Gas Leakage Detection and Classification using IoT and Machine Learning

Sari présente en 2026 un système de détection et de classification des fuites de gaz basé sur l'Internet des objets et le Machine Learning [2].

Le système utilise les capteurs MQ-2, MQ-7 et MQ-135 associés à une carte ESP32. Les données sont exploitées à l'aide d'un modèle Support Vector Machine (SVM), avec une plateforme Firebase pour la gestion des informations.

L'article présente une approche intéressante car il ne se limite pas à la collecte des mesures. Il propose également une étape de classification automatique.

La relation avec notre projet est directe au niveau du matériel utilisé, puisque les mêmes trois capteurs et le même type de microcontrôleur sont concernés.

Une évolution possible de notre système serait d'ajouter une étape de classification basée sur les données collectées. Un modèle de Machine Learning pourrait ainsi apprendre à distinguer différents profils de mesures, à condition de disposer d'un jeu de données représentatif et correctement étiqueté.

== Article 3 : Système de surveillance du CO et du CO2 avec MQ-7 et MQ-135

Kurniawan, Sulistiyanti et Murdika ont proposé en 2023 un système de surveillance utilisant les capteurs MQ-7 et MQ-135 [3].

Le système est intégré à une carte ESP32 et utilise notamment un écran LCD, un buzzer et une communication Telegram pour transmettre des notifications.

Ce travail montre l'intérêt de combiner plusieurs capteurs afin d'obtenir différentes informations concernant l'environnement.

La relation avec notre projet se situe dans l'utilisation du MQ-7 et du MQ-135 ainsi que dans l'intégration d'une carte ESP32.

La différence principale concerne la méthode de communication et de visualisation. L'article utilise Telegram pour les notifications, tandis que notre architecture s'appuie sur MQTT, HiveMQ, Mosquitto et Streamlit.

Il convient de préciser que les indications concernant le CO2 associées au MQ-135 dans cet article correspondent à l'application présentée par ses auteurs. Une mesure fiable du CO2 nécessite une méthode de calibration et de validation appropriée.

== Article 4 : IoT-Based Kitchen Monitoring System with ESP32 and Firebase Realtime

Rahayu, Octa et Hardiyanto ont présenté en 2026 un système de surveillance d'environnement de cuisine utilisant une carte ESP32 et Firebase Realtime [4].

Le système utilise notamment le MQ-2 pour la surveillance du gaz associé au GPL et le MQ-135 pour la qualité de l'air. D'autres composants, comme un capteur DHT11 et un LDR, complètent le dispositif.

Les données sont transmises vers Firebase et peuvent être consultées à travers une application Android.

Ce travail est intéressant pour notre étude puisqu'il montre une application concrète de plusieurs capteurs dans une architecture IoT.

Notre projet adopte une approche différente pour la communication et la visualisation. Au lieu d'utiliser Firebase comme plateforme centrale, nous utilisons deux brokers MQTT et un relais Python afin de transférer les informations vers une application Streamlit.

== Synthèse comparative des travaux

#figure(
  table(
    columns: (1.25fr, 1fr, 1fr, 1.3fr),
    inset: 5pt,
    stroke: 0.5pt,
    fill: (_, row) => if row == 0 { luma(230) },
    [*Travail*], [*Capteurs*], [*Carte*], [*Communication / plateforme*],
    [Easterline et al. (2024)], [MQ-2, MQ-7, MQ-8, MQ-135], [ESP32], [Plateforme IoT et visualisation],
    [Sari (2026)], [MQ-2, MQ-7, MQ-135], [ESP32], [Firebase et SVM],
    [Kurniawan et al. (2023)], [MQ-7, MQ-135], [ESP32], [Telegram],
    [Rahayu et al. (2026)], [MQ-2, MQ-135, DHT11, LDR], [ESP32], [Firebase et Android],
    [Notre projet], [MQ-2, MQ-7, MQ-135], [ESP32], [HiveMQ, Python, Mosquitto et Streamlit],
  ),
  caption: [Comparaison des travaux étudiés avec notre projet],
)

== Relation entre les travaux scientifiques et notre projet

L'analyse des quatre articles montre que l'utilisation des capteurs MQ avec des cartes ESP32 constitue une approche déjà étudiée dans plusieurs travaux consacrés à la surveillance de l'air et à la détection de gaz.

Le premier article est particulièrement pertinent pour notre projet puisqu'il utilise les mêmes trois capteurs principaux, MQ-2, MQ-7 et MQ-135. Il confirme l'intérêt d'une architecture multi-capteurs pour collecter différentes informations relatives à l'environnement.

Le deuxième article présente une approche plus avancée en intégrant un algorithme SVM. Cette méthode montre qu'il est possible d'exploiter les données des capteurs pour réaliser une classification automatique. Notre projet se concentre d'abord sur la collecte, la transmission et la visualisation des mesures. L'ajout d'un modèle de classification peut constituer une perspective d'amélioration.

Le troisième article utilise également le MQ-7 et le MQ-135. Il met en évidence l'intérêt d'une communication permettant de transmettre des informations à distance. Dans notre cas, cette fonction est assurée par MQTT et une architecture composée de deux brokers.

Enfin, le quatrième article montre une autre manière de développer un système IoT de surveillance environnementale, en utilisant Firebase et une application Android. Notre approche repose plutôt sur une architecture MQTT et une interface web réalisée avec Streamlit.

Ainsi, notre contribution se situe principalement dans l'intégration de plusieurs composants logiciels et matériels au sein d'une même chaîne de communication. L'objectif est de mettre en place un système modulaire dans lequel l'acquisition des données, leur transmission et leur visualisation sont assurées par des composants distincts.

// ---------------- 5. Tests ----------------
= Tests et validation

== Validation de la communication MQTT

Une première étape de validation a consisté à vérifier le fonctionnement de la chaîne de communication avec une simulation ESP32 et un capteur LDR.

Le LDR a été utilisé pour vérifier l'acquisition d'une valeur, la publication MQTT et la réception du message sur le broker local.

Un exemple de message reçu est :

```json
{
  "luminosity": 627,
  "led": false
}
```

La réception de ce message par Mosquitto confirme le fonctionnement de la communication entre le broker distant et le broker local pour ce scénario de test.

== Limites de cette validation

Ce test valide la chaîne de transmission des messages, mais il ne constitue pas une validation expérimentale de la détection de gaz.

La validation complète de la partie gaz nécessite notamment :

- La connexion effective des capteurs MQ à l'ESP32.
- La vérification de la lecture des valeurs analogiques.
- La prise en compte des conditions de fonctionnement des capteurs.
- Une calibration adaptée à chaque capteur.
- La vérification de la transmission des données de chaque capteur.
- La comparaison des résultats avec des références de mesure fiables.

Les essais doivent être réalisés dans des conditions contrôlées et avec un encadrement approprié, sans provoquer volontairement de fuite ou d'exposition à des gaz dangereux.

== Limites techniques

Plusieurs limites doivent être prises en compte :

- Les capteurs MQ présentent une sensibilité à plusieurs substances et ne sont pas tous sélectifs.
- Les mesures brutes ne représentent pas directement des concentrations exactes.
- Les capteurs nécessitent une période de préchauffage et des conditions de fonctionnement adaptées.
- Le MQ-7 nécessite un cycle de chauffage spécifique.
- Un broker MQTT public ne fournit pas, à lui seul, une garantie de confidentialité.
- La disponibilité du système dépend de la connexion réseau et du fonctionnement des différents composants.

// ---------------- 6. Perspectives ----------------
= Perspectives

Plusieurs améliorations peuvent être envisagées pour faire évoluer le système.

== Calibration des capteurs

La calibration permettrait d'améliorer l'interprétation des valeurs fournies par les capteurs. Elle est nécessaire avant toute estimation de concentration en ppm.

== Intégration du Machine Learning

À partir d'un ensemble de mesures collectées et étiquetées, un modèle de Machine Learning pourrait être entraîné pour distinguer différents profils de fonctionnement.

L'approche SVM présentée dans le travail de Sari [2] constitue une piste intéressante.

== Amélioration du tableau de bord

Le tableau de bord pourrait être enrichi avec :

- Des graphiques historiques.
- Des indicateurs de qualité des données.
- Des notifications lorsque des seuils validés sont dépassés.
- Un historique des événements.
- Une interface de suivi de l'état des capteurs.

== Sécurisation de la communication

Une évolution importante serait l'utilisation d'une communication MQTT sécurisée avec authentification et chiffrement, ainsi que la mise en place de contrôles d'accès aux topics.

// ---------------- Conclusion ----------------
= Conclusion générale

Ce rapport a présenté la conception d'un système IoT destiné à la surveillance de l'environnement et à la détection de certains gaz.

La solution repose sur une carte ESP32 associée à trois capteurs de la famille MQ : MQ-2, MQ-7 et MQ-135. Chaque capteur apporte une information complémentaire concernant les gaz combustibles, le monoxyde de carbone et la qualité générale de l'air.

L'architecture logicielle proposée utilise le protocole MQTT pour transmettre les données vers HiveMQ. Un programme Python assure ensuite le transfert des messages vers un broker Mosquitto exécuté dans Docker. Enfin, Streamlit permet de développer une interface web destinée à la visualisation des données.

L'étude bibliographique a permis d'identifier plusieurs travaux similaires utilisant les capteurs MQ, l'ESP32 et différentes plateformes IoT. Cette comparaison montre que notre approche s'inscrit dans le domaine des systèmes connectés de surveillance environnementale, tout en proposant une architecture de communication basée sur MQTT et une interface de supervision avec Streamlit.

Les prochaines étapes concernent principalement la validation expérimentale des trois capteurs, leur calibration et l'amélioration du traitement des mesures. L'intégration éventuelle d'un modèle de Machine Learning pourrait ensuite permettre de passer d'une simple surveillance à une analyse intelligente des données.

// ---------------- Références ----------------
#heading(numbering: none)[Références bibliographiques]

#set par(hanging-indent: 1.5em, justify: false)

[1] L. M. Easterline, A.-Z. R. Putri, P. S. Atmaja, A. L. Dewi et A. Prasetyo, "Smart Air Monitoring with IoT-based MQ-2, MQ-7, MQ-8, and MQ-135 Sensors using NodeMCU ESP32," _Procedia Computer Science_, vol. 245, pp. 815–824, 2024. doi: 10.1016/j.procs.2024.10.308.

[2] M. E. B. Sari, "Sistem Deteksi dan Klasifikasi Kebocoran Gas Berbasis Internet of Things dan Machine Learning Menggunakan Support Vector Machine," _Jurnal Informatika dan Teknik Elektro Terapan_, vol. 14, no. 3, 2026. doi: 10.23960/jitet.v14i3.9932.

[3] D. Kurniawan, S. R. Sulistiyanti et U. Murdika, "Sistem Pemantau Gas Karbon Monoksida (CO) dan Karbon Dioksida (CO2) Menggunakan Sensor MQ7 dan MQ-135 Terintegrasi Telegram," _Jurnal Informatika dan Teknik Elektro Terapan_, vol. 11, no. 2, pp. 200–206, 2023. doi: 10.23960/jitet.v11i2.2963.

[4] F. Rahayu, A. Octa et H. Hardiyanto, "IoT-Based Kitchen Monitoring System with ESP32 and Firebase Realtime," _ELKOMIKA: Jurnal Teknik Energi Elektrik, Teknik Telekomunikasi, dan Teknik Elektronika_, vol. 14, no. 1, 2026. doi: 10.26760/elkomika.v14i1.96.
