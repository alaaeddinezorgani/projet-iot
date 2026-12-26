#set document(
  title: "Design and Implementation of an IoT Gas Monitoring and Detection System",
  author: "Mesbahi Mohamed Abedullah",
)

#set page(
  paper: "a4",
  margin: (top: 2.3cm, bottom: 2.3cm, left: 2.5cm, right: 2.5cm),
)

#set text(font: "New Computer Modern", size: 11pt, lang: "en")
#set par(justify: true, leading: 0.7em, spacing: 0.8em)
#set heading(numbering: "1.1")

#align(center)[
  #text(size: 15pt, weight: "bold")[M'HAMED BOUGARA UNIVERSITY OF BOUMERDÈS]
  #v(0.3cm)
  #text(size: 13pt)[Department of Computer Science]
  #v(2cm)
  #text(size: 21pt, weight: "bold")[TECHNICAL REPORT]
  #v(0.5cm)
  #text(size: 17pt, weight: "bold")[
    Design and Implementation of an IoT Gas Monitoring and Detection System
  ]
  #v(1.5cm)
  #line(length: 75%)
  #v(1cm)
  *Prepared by:* Mesbahi Mohamed Abedullah
  #v(0.4cm)
  *Program:* Master's in Applied Artificial Intelligence
  #v(0.4cm)
  *Academic year:* 2026–2027
  #v(1.5cm)
  #line(length: 75%)
]

#pagebreak()

#outline(title: "Table of Contents", depth: 3)

#pagebreak()

#heading(numbering: none)[Abstract]

The Internet of Things (IoT) makes it possible to connect sensors, embedded systems and applications in order to collect, transmit and exploit data. In the field of environmental monitoring, this technology can be used to track the presence of certain gases and detect situations that require special attention.

This report presents the design of an IoT gas monitoring and detection system based on an ESP32 board and three sensors from the MQ family: MQ-2, MQ-7 and MQ-135. Each sensor has a different sensitivity and contributes to monitoring several parameters related to air quality and the presence of gases.

The acquired data is intended to be transmitted via the MQTT protocol to a remote HiveMQ broker. A Python program then acts as a relay between this broker and a Mosquitto broker running in Docker. Finally, an application developed with Streamlit is used to visualize the received data.

A literature review of four scientific works allows this architecture to be compared with similar IoT systems using MQ sensors, ESP32 boards and communication platforms.

*Keywords:* IoT, ESP32, MQ-2, MQ-7, MQ-135, MQTT, HiveMQ, Mosquitto, Python, Streamlit, gas detection.

= General Introduction

Air quality monitoring and the detection of certain gases are important applications of embedded systems and the Internet of Things. In various environments, the presence of combustible gases, smoke or carbon monoxide can pose a risk to people and facilities.

Traditional monitoring systems may have certain limitations, particularly in terms of remote data collection, centralization of information and continuous visualization of measurements.

The Internet of Things offers a solution that makes it possible to connect sensors to a computing platform. Measurements can thus be acquired by a microcontroller, transmitted across a network and displayed on a supervision interface.

In this context, our work consists of designing a monitoring system based on an ESP32 board and several gas sensors from the MQ family. The data is communicated using the MQTT protocol, then processed by a Python application.

== Problem Statement

How can an IoT system be designed that is capable of collecting measurements from several gas sensors, transmitting this information over MQTT and visualizing it on a supervision interface?

== Objectives

The main objectives of this work are:

- To study the characteristics of the MQ-2, MQ-7 and MQ-135 sensors.
- To use an ESP32 board for data acquisition.
- To set up communication based on the MQTT protocol.
- To use HiveMQ as the remote MQTT broker.
- To develop a Python program to forward messages to Mosquitto.
- To run Mosquitto in a Docker environment.
- To develop a visualization interface with Streamlit.
- To study similar scientific works in order to position our approach.

= Study of Components and Technologies

== Overall System Architecture

The system relies on several hardware and software components that ensure data acquisition, transmission and visualization.

#align(center)[
  #box(
    width: 90%,
    stroke: 1pt + gray,
    radius: 5pt,
    inset: 12pt,
  )[
    #align(center)[
      #strong[Gas sensors] \
      MQ-2 · MQ-7 · MQ-135 \
      #text(size: 17pt)[↓] \
      #strong[ESP32 board] \
      Measurement acquisition and processing \
      #text(size: 17pt)[↓] \
      #strong[Wi-Fi and MQTT] \
      #text(size: 17pt)[↓] \
      #strong[HiveMQ broker] \
      #text(size: 17pt)[↓] \
      #strong[Python relay] \
      #text(size: 17pt)[↓] \
      #strong[Mosquitto in Docker] \
      #text(size: 17pt)[↓] \
      #strong[Streamlit application] \
      Data visualization
    ]
  ]
]

This architecture separates the system's different functions. The ESP32 handles data acquisition, MQTT handles their transmission, Python performs the transfer between the two brokers, and Streamlit presents the information to the user.

== ESP32 Board

The ESP32 is a microcontroller with built-in Wi-Fi and Bluetooth capabilities. It is well suited to IoT projects since it allows various sensors to be connected and their measurements to be transmitted to remote services.

In our system, the ESP32 is mainly responsible for:

- Reading the values provided by the sensors.
- Initial processing of the measurements.
- Connecting to the Wi-Fi network.
- Publishing the data to the MQTT broker.

== Gas Sensors Used

The system is designed to use three sensors from the MQ family. These sensors rely on a gas detection technology based on the variation in resistance of a sensitive material.

=== MQ-2 Sensor

The MQ-2 is a sensor used to detect several combustible gases and smoke. It is sensitive to various gases, notably LPG, propane, butane and methane.

In our system, the MQ-2 contributes to monitoring the presence of combustible gases and smoke.

=== MQ-7 Sensor

The MQ-7 is mainly intended for detecting carbon monoxide (CO).

It uses a specific heating cycle to obtain measurements suited to its operation. This behavior must be taken into account when designing the acquisition program.

In our system, the MQ-7 is intended to monitor the presence of carbon monoxide.

=== MQ-135 Sensor

The MQ-135 is a sensor used for general air quality monitoring. It is sensitive to several compounds and gases, notably ammonia, certain organic vapors and smoke.

On its own, it does not make it possible to precisely identify a particular gas. Suitable calibration and processing methods are required to interpret its measurements.

In our system, the MQ-135 complements the other two sensors by providing additional information on air quality.

=== Comparison of the Three Sensors

#table(
  columns: (1fr, 2fr, 2fr),
  inset: 7pt,
  stroke: 0.5pt,
  table.header[*Sensor*][*Main function*][*Use in the project*],
  [MQ-2], [Combustible gases and smoke], [Monitoring of combustible gases],
  [MQ-7], [Carbon monoxide (CO)], [CO monitoring],
  [MQ-135], [General air quality and several compounds], [Complementary air monitoring],
)

MQ sensors generally provide analog electrical values. These values do not directly correspond to an exact concentration in ppm. Individual calibration and interpretation based on the sensor's technical characteristics are necessary before presenting concentrations.

== MQTT Protocol

MQTT (Message Queuing Telemetry Transport) is a lightweight communication protocol designed for exchanging messages between connected devices.

It is based on a Publish/Subscribe model:

- Publisher: the device that publishes the data.
- Broker: the server that receives and distributes messages.
- Subscriber: the client that subscribes to a topic to receive messages.

In our architecture, the ESP32 acts as the Publisher. The HiveMQ broker receives the messages and the Python program retrieves them to forward them to Mosquitto.

== HiveMQ

HiveMQ provides an MQTT broker that allows IoT devices to communicate over the Internet.

In our project, the public HiveMQ broker is used to receive the messages published by the ESP32.

Connection parameters used in the prototype:

- Address: `broker.hivemq.com`
- Port: `1883`
- Protocol: MQTT
- Network: Wi-Fi

Using a public broker makes it easier to test remote communication. However, a public environment should not be used to transmit sensitive information.

== Mosquitto and Docker

Eclipse Mosquitto is an open-source MQTT broker. It receives and distributes MQTT messages to connected clients.

In our project, Mosquitto runs in a Docker container. This approach simplifies installing and running the broker in an isolated environment.

The container used is named `mosquitto-iot`. Local port 1884 is forwarded to port 1883 of the container.

== Python and Streamlit

Python is used to develop the relay program between HiveMQ and Mosquitto.

Streamlit is a Python framework for creating interactive web interfaces. It is used to develop a supervision dashboard.

The dashboard aims to display the received measurements, track their evolution and make the information easier to interpret.

= Design and Implementation of the System

== Operating Principle

The overall operation of the system is organized into several steps.

+ The sensors measure the parameters related to the presence of gas and air quality.
+ The ESP32 acquires the analog values.
+ The measurements are organized into a structured message.
+ The ESP32 publishes the message to HiveMQ over MQTT.
+ The Python program receives the message from HiveMQ.
+ The Python program republishes the message to Mosquitto.
+ The Streamlit application retrieves the information from Mosquitto.
+ The data is displayed on the dashboard.

== Data Acquisition

The acquisition phase consists of retrieving the values provided by the sensors connected to the ESP32.

Each sensor has an analog output that can be connected to an ADC input of the ESP32, while respecting electrical limits and manufacturer recommendations.

The acquired values can be represented by the following variables:

- `mq2_value`: analog value of the MQ-2.
- `mq7_value`: analog value of the MQ-7.
- `mq135_value`: analog value of the MQ-135.

These values constitute the system's initial data. Converting them into gas concentrations requires specific calibration.

== Message Structuring

To facilitate data exchange, a JSON format can be used.

Example message structure:

```json
{
  "mq2": 420,
  "mq7": 315,
  "mq135": 510
}
```

This example represents illustrative analog values and not actual concentrations in ppm.

Using the JSON format makes it possible to structure the information and facilitate its processing in Python.

== MQTT Publishing from the ESP32

After acquiring the measurements, the ESP32 establishes a Wi-Fi connection and then a connection to the HiveMQ broker.

Once the connection is established, it publishes the values on an MQTT topic.

A possible topic for the project is:

```text
momohi/iot/gas
```

The data can then be received by clients subscribed to this topic.

== Python Relay

The Python program handles communication between the remote HiveMQ broker and the local Mosquitto broker.

This step is important in our architecture because it allows messages received from the Internet to be transferred to the local environment.

The relay uses the `paho-mqtt` library to manage MQTT connections and exchanges.

Its general operation is as follows:

- Establish a connection with HiveMQ.
- Subscribe to the topic used by the ESP32.
- Receive the published messages.
- Establish a connection with Mosquitto.
- Republish the received messages on the corresponding local topic.

This organization makes it possible to separate remote communication from local communication.

== Mosquitto Broker in Docker

The Mosquitto broker runs in a Docker container named `mosquitto-iot`.

The configuration used in the prototype allows the local broker to be accessed through:

```text
127.0.0.1:1884
```

Port 1884 on the host machine is mapped to port 1883 of the container.

Local applications can thus connect to Mosquitto to receive the messages forwarded by the Python relay.

== Streamlit Dashboard

The Streamlit application represents the final stage of the processing chain.

It presents the data received from Mosquitto in an understandable form.

The planned features are:

- Displaying the latest value of each sensor.
- Visualizing the evolution of the measurements.
- Showing the status of data reception.
- Displaying indicators to flag values that require verification.

Alert thresholds must be determined based on technical references and calibrated measurements. Raw sensor values should not be directly interpreted as exact concentrations.

= Literature Review

This section presents four scientific works related to air monitoring and gas detection using MQ sensors and IoT technologies.

== Article 1: Smart Air Monitoring with IoT-based MQ Sensors using NodeMCU ESP32

Easterline and collaborators presented in 2024 an air monitoring system using several sensors from the MQ family combined with a NodeMCU ESP32 board [1].

The work notably uses the MQ-2, MQ-7, MQ-8 and MQ-135 sensors. The goal is to collect several pieces of information regarding air quality and transmit the measurements to a platform for consultation.

This work is particularly close to our project since the three sensors MQ-2, MQ-7 and MQ-135 are also used in our design.

The main relationship between the two works concerns the use of a multi-sensor architecture connected to an ESP32 microcontroller.

Our project adopts this acquisition approach, but places emphasis on the MQTT communication chain with HiveMQ, a Python relay, Mosquitto and a Streamlit interface.

== Article 2: Gas Leakage Detection and Classification using IoT and Machine Learning

Sari presents in 2026 a gas leak detection and classification system based on the Internet of Things and Machine Learning [2].

The system uses the MQ-2, MQ-7 and MQ-135 sensors combined with an ESP32 board. The data is processed using a Support Vector Machine (SVM) model, with a Firebase platform for managing the information.

The article presents an interesting approach because it is not limited to collecting measurements. It also proposes an automatic classification step.

The relationship with our project is direct in terms of the hardware used, since the same three sensors and the same type of microcontroller are involved.

A possible evolution of our system would be to add a classification step based on the collected data. A Machine Learning model could thus learn to distinguish different measurement profiles, provided a representative and properly labeled dataset is available.

== Article 3: CO and CO#sub[2] Monitoring System with MQ-7 and MQ-135

Kurniawan, Sulistiyanti and Murdika proposed in 2023 a monitoring system using the MQ-7 and MQ-135 sensors [3].

The system is integrated with an ESP32 board and notably uses an LCD screen, a buzzer and Telegram communication to send notifications.

This work demonstrates the value of combining several sensors to obtain various pieces of information about the environment.

The relationship with our project lies in the use of the MQ-7 and MQ-135 as well as the integration of an ESP32 board.

The main difference concerns the method of communication and visualization. The article uses Telegram for notifications, whereas our architecture relies on MQTT, HiveMQ, Mosquitto and Streamlit.

It should be noted that the CO#sub[2] indications associated with the MQ-135 in this article correspond to the application presented by its authors. A reliable CO#sub[2] measurement requires an appropriate calibration and validation method.

== Article 4: IoT-Based Kitchen Monitoring System with ESP32 and Firebase Realtime

Rahayu, Octa and Hardiyanto presented in 2026 a kitchen environment monitoring system using an ESP32 board and Firebase Realtime [4].

The system notably uses the MQ-2 for monitoring gas associated with LPG and the MQ-135 for air quality. Other components, such as a DHT11 sensor and an LDR, complete the device.

The data is transmitted to Firebase and can be accessed through an Android application.

This work is of interest for our study since it shows a concrete application of several sensors in an IoT architecture.

Our project adopts a different approach for communication and visualization. Instead of using Firebase as a central platform, we use two MQTT brokers and a Python relay to transfer information to a Streamlit application.

== Comparative Summary of the Works

#table(
  columns: (1.25fr, 1fr, 1fr, 1.3fr),
  inset: 5pt,
  stroke: 0.5pt,
  table.header[*Work*][*Sensors*][*Board*][*Communication / platform*],
  [Easterline et al. (2024)], [MQ-2, MQ-7, MQ-8, MQ-135], [ESP32], [IoT platform and visualization],
  [Sari (2026)], [MQ-2, MQ-7, MQ-135], [ESP32], [Firebase and SVM],
  [Kurniawan et al. (2023)], [MQ-7, MQ-135], [ESP32], [Telegram],
  [Rahayu et al. (2026)], [MQ-2, MQ-135, DHT11, LDR], [ESP32], [Firebase and Android],
  [*Our project*], [MQ-2, MQ-7, MQ-135], [ESP32], [HiveMQ, Python, Mosquitto and Streamlit],
)

== Relationship Between the Scientific Works and Our Project

The analysis of the four articles shows that the use of MQ sensors with ESP32 boards is an approach already studied in several works devoted to air monitoring and gas detection.

The first article is particularly relevant to our project since it uses the same three main sensors, MQ-2, MQ-7 and MQ-135. It confirms the value of a multi-sensor architecture for collecting different pieces of information about the environment.

The second article presents a more advanced approach by integrating an SVM algorithm. This method shows that it is possible to exploit sensor data to perform automatic classification. Our project focuses first on the collection, transmission and visualization of measurements. Adding a classification model could constitute a future improvement.

The third article also uses the MQ-7 and the MQ-135. It highlights the value of communication that allows information to be transmitted remotely. In our case, this function is handled by MQTT and an architecture composed of two brokers.

Finally, the fourth article shows another way of developing an environmental monitoring IoT system, using Firebase and an Android application. Our approach instead relies on an MQTT architecture and a web interface built with Streamlit.

Thus, our contribution lies mainly in the integration of several software and hardware components within a single communication chain. The goal is to set up a modular system in which data acquisition, transmission and visualization are handled by separate components.

= Testing and Validation

== Validation of MQTT Communication

A first validation step consisted of verifying the operation of the communication chain using an ESP32 simulation and an LDR sensor.

The LDR was used to verify the acquisition of a value, MQTT publishing and reception of the message on the local broker.

An example of a received message is:

```json
{
  "luminosity": 627,
  "led": false
}
```

The reception of this message by Mosquitto confirms that communication between the remote broker and the local broker works for this test scenario.

== Limitations of This Validation

This test validates the message transmission chain, but it does not constitute an experimental validation of gas detection.

Full validation of the gas-related part requires in particular:

- Actually connecting the MQ sensors to the ESP32.
- Verifying the reading of the analog values.
- Taking into account the sensors' operating conditions.
- Calibration suited to each sensor.
- Verifying the transmission of data from each sensor.
- Comparing the results with reliable measurement references.

Tests must be carried out under controlled conditions and with appropriate supervision, without intentionally causing a leak or exposure to dangerous gases.

== Technical Limitations

Several limitations must be taken into account:

- MQ sensors are sensitive to several substances and are not all selective.
- Raw measurements do not directly represent exact concentrations.
- The sensors require a warm-up period and suitable operating conditions.
- The MQ-7 requires a specific heating cycle.
- A public MQTT broker does not, by itself, provide a guarantee of confidentiality.
- The availability of the system depends on the network connection and the operation of the various components.

= Future Work

Several improvements can be considered to further develop the system.

== Sensor Calibration

Calibration would improve the interpretation of the values provided by the sensors. It is necessary before any estimation of concentration in ppm.

== Machine Learning Integration

From a set of collected and labeled measurements, a Machine Learning model could be trained to distinguish different operating profiles.

The SVM approach presented in Sari's work [2] constitutes an interesting avenue.

== Dashboard Improvement

The dashboard could be enriched with:

- Historical charts.
- Data quality indicators.
- Notifications when validated thresholds are exceeded.
- An event history.
- A sensor status monitoring interface.

== Securing Communication

An important evolution would be the use of secure MQTT communication with authentication and encryption, as well as the implementation of access controls on topics.

= General Conclusion

This report presented the design of an IoT system intended for environmental monitoring and the detection of certain gases.

The solution is based on an ESP32 board combined with three sensors from the MQ family: MQ-2, MQ-7 and MQ-135. Each sensor provides complementary information regarding combustible gases, carbon monoxide and overall air quality.

The proposed software architecture uses the MQTT protocol to transmit data to HiveMQ. A Python program then handles forwarding the messages to a Mosquitto broker running in Docker. Finally, Streamlit is used to develop a web interface for data visualization.

The literature review identified several similar works using MQ sensors, the ESP32 and various IoT platforms. This comparison shows that our approach fits within the field of connected environmental monitoring systems, while proposing a communication architecture based on MQTT and a supervision interface with Streamlit.

The next steps mainly concern the experimental validation of the three sensors, their calibration and the improvement of measurement processing. The eventual integration of a Machine Learning model could then make it possible to move from simple monitoring to intelligent data analysis.

#heading(numbering: none)[References]

[1] L. M. Easterline, A.-Z. R. Putri, P. S. Atmaja, A. L. Dewi and A. Prasetyo, "Smart Air Monitoring with IoT-based MQ-2, MQ-7, MQ-8, and MQ-135 Sensors using NodeMCU ESP32," #emph[Procedia Computer Science], vol. 245, pp. 815–824, 2024. doi: 10.1016/j.procs.2024.10.308.

[2] M. E. B. Sari, "Sistem Deteksi dan Klasifikasi Kebocoran Gas Berbasis Internet of Things dan Machine Learning Menggunakan Support Vector Machine," #emph[Jurnal Informatika dan Teknik Elektro Terapan], vol. 14, no. 3, 2026. doi: 10.23960/jitet.v14i3.9932.

[3] D. Kurniawan, S. R. Sulistiyanti and U. Murdika, "Sistem Pemantau Gas Karbon Monoksida (CO) dan Karbon Dioksida (CO2) Menggunakan Sensor MQ7 dan MQ-135 Terintegrasi Telegram," #emph[Jurnal Informatika dan Teknik Elektro Terapan], vol. 11, no. 2, pp. 200–206, 2023. doi: 10.23960/jitet.v11i2.2963.

[4] F. Rahayu, A. Octa and H. Hardiyanto, "IoT-Based Kitchen Monitoring System with ESP32 and Firebase Realtime," #emph[ELKOMIKA: Jurnal Teknik Energi Elektrik, Teknik Telekomunikasi, dan Teknik Elektronika], vol. 14, no. 1, 2026. doi: 10.26760/elkomika.v14i1.96.
